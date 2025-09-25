import sys
import threading
import time
import json
import datetime
from typing import (
    Callable,
    Dict,
    Optional,
    Tuple,
    Generator,
    List
)
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QListWidget,
    QListWidgetItem,
    QMessageBox
)
from PyQt5.QtCore import (
    pyqtSignal,
    QObject,
    Qt,
    QSize
)
from PyQt5.QtGui import QFont, QFontMetrics, QIcon

import numpy as np
import pyaudio
import pyqtgraph as pg

from xfyunsdkspeech.rtasr_client import RtasrClient, RtasrCallback
import os
from dotenv import load_dotenv
import hmac
import base64
import hashlib

# 加载环境变量
load_dotenv()
print("[Main] .env variables loaded.")

# 讯飞配置
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')
print(f"[Main] APP_ID: {'Loaded' if APP_ID else 'Not Found'}, API_KEY: {'Loaded' if API_KEY else 'Not Found'}")


# 音频参数
CHUNK_SIZE = 1280  # 与讯飞RTASR推荐的CHUNK一致
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
WAVEFORM_BUFFER_SIZE = 2048
# 音频发送间隔（40ms，符合讯飞推荐）
AUDIO_SEND_INTERVAL = 0.04  # 40ms
# 超时时间（15秒，符合讯飞要求）
UPLOAD_TIMEOUT = 15.0

# --- 新增: 会话数据存储文件 ---
SESSIONS_FILE = "sessions.json"
print(f"[Main] Session file set to: {SESSIONS_FILE}")


class SignalEmitter(QObject):
    """线程安全的信号发射器，用于ASR事件"""
    start_signal = pyqtSignal(dict)
    begin_signal = pyqtSignal(dict)
    change_signal = pyqtSignal(str, int)  # 增加角色ID参数
    end_signal = pyqtSignal(str, int)     # 增加角色ID参数
    complete_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(dict)
    status_signal = pyqtSignal(str)
    new_message_signal = pyqtSignal(str, int, str)  # 新增：会话记录信号（内容、角色、时间戳）


class AsrListener(RtasrCallback):
    """讯飞ASR回调处理器，实现角色区分"""
    def __init__(self, signals: SignalEmitter) -> None:
        super().__init__()
        self._signals = signals
        self._cache: Dict[int, Tuple[str, int]] = {}  # (文本, 角色ID)
        self._current_idx: int = -1
        self._current_role: int = 1  # 当前角色ID（从1开始）
        self._segment_ended: Dict[int, bool] = {}  # 记录每个segment的结束状态
        print("[AsrListener] Initialized.")

    def chunk(self, chunk: str, **kwargs) -> None:
        """处理每个识别片段，适配实际返回的数据格式"""
        # print(f"[AsrListener] Received chunk: {chunk[:150]}...") # Optional: for very detailed debugging
        try:
            data = json.loads(chunk)
            
            # 1. 处理错误信息（服务端异常）
            if "code" in data and data["code"] != 0:
                error_msg = data.get("message", "未知错误")
                print(f"[AsrListener] Error from server: code={data['code']}, message={error_msg}")
                self._signals.error_signal.emit({"message": error_msg})
                self._signals.status_signal.emit(f"错误: {error_msg}")
                return
            
            # 2. 处理识别开始状态（ls为true表示会话开始）
            if "ls" in data and data["ls"] is True:
                print("[AsrListener] Recognition session started (ls=True). Resetting states.")
                self._signals.start_signal.emit(data)
                self._signals.status_signal.emit("开始识别")
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()  # 清空segment结束状态
                self._current_role = 1  # 重置角色
                # 发送会话开始记录
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[AsrListener] Emitting new_message_signal for session start at {start_time}.")
                self._signals.new_message_signal.emit("=== 会话开始 ===", 0, start_time)
                return
            
            # 3. 处理中文识别结果（核心：提取文本+角色ID，发射信号）
            if "cn" in data and "st" in data["cn"]:
                cn_data = data["cn"]
                # 结果类型修正：type=1=中间结果，type=0=最终结果
                result_type = cn_data["st"]["type"]  
                seg_id = data.get("seg_id", self._current_idx + 1)  # 结果序号
                full_text = ""
                role_ids = []  # 收集所有角色ID（rl字段）

                # 3.1 初始化该segment的结束状态
                if seg_id not in self._segment_ended:
                    self._segment_ended[seg_id] = False
                
                # 3.2 遍历多层嵌套，提取文本和角色ID
                if "rt" in cn_data["st"]:
                    for rt_item in cn_data["st"]["rt"]:
                        if "ws" in rt_item:
                            for ws_item in rt_item["ws"]:
                                if "cw" in ws_item:
                                    for cw_item in ws_item["cw"]:
                                        # 累加文本（去除多余空格）
                                        word = cw_item.get("w", "").strip()
                                        if word:
                                            full_text += word
                                        # 收集角色ID（rl：角色切换时非0，否则0）
                                        if "rl" in cw_item:
                                            role_ids.append(int(cw_item["rl"]))
                
                # 3.3 处理文本（去除末尾多余空格）
                full_text = full_text.strip()
                if not full_text:
                    # print(f"[AsrListener] Ignoring empty text for seg_id {seg_id}.")
                    return  # 空文本不处理
                
                # 3.4 确定当前角色ID（取第一个非0值，无则用上次角色ID）
                current_role = self._current_role  # 默认用上次角色
                for rl in role_ids:
                    if rl != 0:
                        current_role = rl
                        if self._current_role != rl:
                            print(f"[AsrListener] Role changed from {self._current_role} to {rl}.")
                            self._current_role = rl  # 更新当前角色
                        break
                
                # 获取当前时间戳（用于会话记录）
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                # 3.5 按结果类型发射信号
                if result_type == "1":
                    # 中间结果：实时更新UI临时气泡
                    print(f"[AsrListener] Emitting change_signal (intermediate): Role={current_role}, Text='{full_text}'")
                    self._signals.change_signal.emit(full_text, current_role)
                
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    # 最终结果：固定UI气泡+记录会话
                    print(f"[AsrListener] Emitting end_signal (final): Role={current_role}, Text='{full_text}'")
                    self._signals.end_signal.emit(full_text, current_role)
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id
                    self._segment_ended[seg_id] = True  # 标记该segment已结束
                    # 发射会话记录信号（包含时间戳）
                    print(f"[AsrListener] Emitting new_message_signal (final record): Role={current_role}, Time='{current_time}'")
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                
                elif result_type == "0" and self._segment_ended[seg_id]:
                    # 重复的最终结果，忽略不处理
                    print(f"[AsrListener] Ignoring duplicate final result for seg_id {seg_id}: '{full_text}'")
                
                elif result_type == "2":
                    # 识别结束：通知UI+记录会话结束
                    print("[AsrListener] Emitting complete_signal (recognition finished).")
                    self._signals.complete_signal.emit(data)
                    self._signals.status_signal.emit("识别完成")
                    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"[AsrListener] Emitting new_message_signal for session end at {end_time}.")
                    self._signals.new_message_signal.emit("=== 会话结束 ===", 0, end_time)
                
                else:
                    print(f"[AsrListener] WARNING: Unknown result_type encountered: {result_type}")

        except json.JSONDecodeError as e:
            err_msg = f"JSON解析错误: {str(e)}, 原始数据: {chunk[:100]}"
            print(f"[AsrListener] ERROR: {err_msg}")
            self._signals.error_signal.emit({"message": err_msg})
        except Exception as e:
            err_msg = f"解析错误: {str(e)}"
            print(f"[AsrListener] ERROR: {err_msg}")
            self._signals.error_signal.emit({"message": err_msg})


class AudioRecorder:
    """音频录制器，负责采集麦克风输入并发送给ASR引擎"""
    def __init__(self) -> None:
        self._is_recording: bool = False
        self._pyaudio: Optional[pyaudio.PyAudio] = None
        self._stream: Optional[pyaudio.Stream] = None
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None  # 保存监听器
        self._thread: Optional[threading.Thread] = None
        self._waveform_data: np.ndarray = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._data_callback: Optional[Callable[[np.ndarray], None]] = None
        self._generator: Optional[Generator] = None
        self._last_send_time: float = 0.0  # 记录上次发送时间，用于超时检测
        print("[AudioRecorder] Initialized.")

    def set_waveform_callback(
        self,
        callback: Callable[[np.ndarray], None]
    ) -> None:
        self._data_callback = callback
        print("[AudioRecorder] Waveform callback has been set.")

    def start(
        self,
        client: RtasrClient,
        listener: AsrListener  # 传入AsrListener实例
    ) -> Tuple[bool, str]:
        print("[AudioRecorder] Start method called.")
        try:
            self._client = client
            self._listener = listener  # 保存listener引用
            self._is_recording = True
            self._last_send_time = time.time()  # 初始化发送时间

            print("[AudioRecorder] Initializing PyAudio...")
            self._pyaudio = pyaudio.PyAudio()
            self._stream = self._pyaudio.open(
                format=AUDIO_FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )
            print("[AudioRecorder] PyAudio stream opened successfully.")

            # 启动识别生成器（获取讯飞返回的结果）
            print("[AudioRecorder] Starting client stream generator.")
            self._generator = client.stream(self._stream)
            
            # 启动录音线程
            print("[AudioRecorder] Starting record loop thread.")
            self._thread = threading.Thread(
                target=self._record_loop,
                daemon=True
            )
            self._thread.start()

            # 启动结果处理线程（将结果传给listener）
            print("[AudioRecorder] Starting result processing thread.")
            self._result_thread = threading.Thread(
                target=self._process_results,
                daemon=True
            )
            self._result_thread.start()

            device_info = self._pyaudio.get_default_input_device_info()
            device_name = device_info.get('name', '未知设备')
            
            success_msg = f"录音开始 - 设备: {device_name}"
            print(f"[AudioRecorder] {success_msg}")
            return True, success_msg

        except Exception as e:
            error_msg = f"录音启动失败: {str(e)}"
            print(f"[AudioRecorder] ERROR: {error_msg}")
            return False, error_msg

    def _record_loop(self) -> None:
        """音频录制循环，负责采集并更新波形，控制发送频率"""
        print("[AudioRecorder] Record loop thread started.")
        try:
            while self._is_recording and self._stream and self._stream.is_active():
                # 检查超时
                current_time = time.time()
                if current_time - self._last_send_time > UPLOAD_TIMEOUT:
                    error_msg = f"音频上传超时（超过{UPLOAD_TIMEOUT}秒）"
                    print(f"[AudioRecorder] ERROR: {error_msg}")
                    if self._listener and hasattr(self._listener, '_signals'):
                        self._listener._signals.error_signal.emit({"message": error_msg})
                    self.stop()
                    return

                # 读取音频数据
                data = self._stream.read(
                    CHUNK_SIZE,
                    exception_on_overflow=False
                )

                # 更新波形数据
                audio_data = np.frombuffer(data, dtype=np.int16)
                normalized = audio_data.astype(np.float32) / 32768.0

                # 移动缓冲区并添加新数据
                shift_size = len(normalized)
                self._waveform_data[:-shift_size] = self._waveform_data[
                    shift_size:]
                self._waveform_data[-shift_size:] = normalized

                if self._data_callback:
                    self._data_callback(self._waveform_data.copy())

                # 更新最后发送时间
                self._last_send_time = current_time

                # 控制发送频率为40ms，避免发送过快
                time.sleep(AUDIO_SEND_INTERVAL)
            
            print("[AudioRecorder] Record loop finished.")

        except Exception as e:
            error_msg = f"录音错误: {e}"
            print(f"[AudioRecorder] ERROR in record loop: {error_msg}")
            # 发送错误信号
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"录音错误: {str(e)}"})

    def _process_results(self) -> None:
        """处理识别结果：将结果传给AsrListener的chunk方法"""
        print("[AudioRecorder] Result processing thread started.")
        if not self._generator or not self._listener:
            print("[AudioRecorder] ERROR: Generator or listener is not available in _process_results.")
            return
            
        try:
            # 遍历生成器，获取讯飞返回的每一条识别结果
            for result in self._generator:
                if not self._is_recording:
                    print("[AudioRecorder] Recording stopped, breaking result loop.")
                    break
                # 调用listener的chunk方法，传递识别结果
                if result:
                    self._listener.chunk(result)
                time.sleep(0.001)
            print("[AudioRecorder] Result processing loop finished.")
        except Exception as e:
            error_msg = f"处理结果错误: {e}"
            print(f"[AudioRecorder] ERROR in result processing: {error_msg}")
            # 错误时发射信号
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"处理结果错误: {str(e)}"})

    def stop(self) -> None:
        """停止录音和识别，发送结束标识"""
        print("[AudioRecorder] Stop method called.")
        self._is_recording = False

        # 发送结束标识
        try:
            if self._client and hasattr(self._client, 'send'):
                end_signal = json.dumps({"end": True}).encode('utf-8')
                self._client.send(end_signal)  # 发送结束标志
                print("[AudioRecorder] Sent 'end: True' signal to server.")
        except Exception as e:
            print(f"[AudioRecorder] ERROR sending end signal: {e}")

        # 等待线程结束
        if self._thread and self._thread.is_alive():
            print("[AudioRecorder] Waiting for record thread to join...")
            self._thread.join(timeout=1.0)
            print("[AudioRecorder] Record thread joined.")
            
        if hasattr(self, '_result_thread') and self._result_thread and self._result_thread.is_alive():
            print("[AudioRecorder] Waiting for result thread to join...")
            self._result_thread.join(timeout=1.0)
            print("[AudioRecorder] Result thread joined.")

        # 关闭音频流
        if self._stream:
            print("[AudioRecorder] Stopping and closing PyAudio stream.")
            self._stream.stop_stream()
            self._stream.close()

        if self._pyaudio:
            print("[AudioRecorder] Terminating PyAudio.")
            self._pyaudio.terminate()

        print("[AudioRecorder] Recording stopped successfully.")

    def get_waveform_data(self) -> np.ndarray:
        return self._waveform_data.copy()


class ModernButton(QPushButton):
    """自定义按钮样式"""
    def __init__(self, text: str, primary: bool = True, icon: Optional[QIcon] = None) -> None:
        super().__init__(text)
        self._primary = primary
        self._icon = icon
        if self._icon:
            self.setIcon(self._icon)
            self.setIconSize(QSize(16, 16))
        self._setup_style()

    def _setup_style(self) -> None:
        if self._primary:
            style = """
                QPushButton {
                    background-color: #007AFF;
                    color: white;
                    border: none;
                    border-radius: 22px;
                    padding: 12px 24px;
                    font-weight: 500;
                    font-size: 14px;
                    min-width: 100px;
                }
                QPushButton:hover {
                    background-color: #0056CC;
                }
                QPushButton:pressed {
                    background-color: #004999;
                    padding: 13px 25px 11px 23px;
                }
                QPushButton:disabled {
                    background-color: #E5E5EA;
                    color: #8E8E93;
                }
            """
        else:
            style = """
                QPushButton {
                    background-color: #8E8E93;
                    color: white;
                    border: none;
                    border-radius: 22px;
                    padding: 12px 24px;
                    font-weight: 500;
                    font-size: 14px;
                    min-width: 100px;
                }
                QPushButton:hover {
                    background-color: #6D6D70;
                }
                QPushButton:pressed {
                    background-color: #48484A;
                    padding: 13px 25px 11px 23px;
                }
                QPushButton:disabled {
                    background-color: #E5E5EA;
                    color: #8E8E93;
                }
            """
        self.setStyleSheet(style)


class ExportButton(ModernButton):
    """导出按钮自定义样式（小型按钮，适配右上角）"""
    def __init__(self, text: str = "导出会话") -> None:
        super().__init__(text, primary=False)
        self._setup_export_style()

    def _setup_export_style(self) -> None:
        # 小型按钮样式，适合右上角布局
        self.setStyleSheet("""
            QPushButton {
                background-color: #34C759;
                color: white;
                border: none;
                border-radius: 18px;
                padding: 8px 16px;
                font-weight: 500;
                font-size: 12px;
                min-width: 80px;
            }
            QPushButton:hover {
                background-color: #28A745;
            }
            QPushButton:pressed {
                background-color: #1F8834;
                padding: 9px 17px 7px 15px;
            }
            QPushButton:disabled {
                background-color: #E5E5EA;
                color: #8E8E93;
            }
        """)
        self.setFixedSize(100, 36)  # 固定大小，避免布局错乱


class ChatBubble(QFrame):
    """聊天气泡组件，支持显示说话人ID"""
    def __init__(
        self,
        text: str,
        role_id: int,
        is_temporary: bool = False
    ) -> None:
        super().__init__()
        self._text = text
        self._role_id = role_id  # 说话人角色ID
        self._is_temporary = is_temporary
        self._setup_ui()

    def _setup_ui(self) -> None:
        """设置聊天气泡UI"""
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)

        # 根据角色ID放置在左侧或右侧
        if self._role_id == 1:
            layout.addStretch(1)

        # 消息气泡 - 包含说话人信息和文本
        bubble_text = f"（说话人{self._role_id}）{self._text}"
        bubble = QLabel(bubble_text)

        bubble.setWordWrap(True)  # 确保长文本自动换行
        bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)

        bubble.setFont(QFont("微软雅黑", 11))
        font_metrics = QFontMetrics(bubble.font())
        text_width = font_metrics.width(bubble_text)

        bubble_padding = 48

        min_width = max(60, text_width + bubble_padding)  # 最小60px
        max_width = 450  # 最大宽度

        if text_width + bubble_padding > max_width:
            bubble.setFixedWidth(max_width)
        else:
            bubble.setFixedWidth(min_width)

        # 根据角色ID设置不同颜色
        if self._role_id == 1:  # 角色1 - 蓝色（医生）
            if self._is_temporary:
                bubble.setStyleSheet(
                    """
                    QLabel {
                        background-color: #C7C7CC;
                        color: white;
                        border-radius: 18px;
                        padding: 10px 14px;
                        margin: 2px;
                    }
                """
                )
            else:
                bubble.setStyleSheet(
                    """
                    QLabel {
                        background-color: #007AFF;
                        color: white;
                        border-radius: 18px;
                        padding: 10px 14px;
                        margin: 2px;
                    }
                """
                )
        elif self._role_id >= 2:  # 角色2及以上 - 绿色（患者）
            if self._is_temporary:
                bubble.setStyleSheet(
                    """
                    QLabel {
                        background-color: #C7CCCA;
                        color: white;
                        border-radius: 18px;
                        padding: 10px 14px;
                        margin: 2px;
                    }
                """
                )
            else:
                bubble.setStyleSheet(
                    """
                    QLabel {
                        background-color: #34C759;
                        color: white;
                        border-radius: 18px;
                        padding: 10px 14px;
                        margin: 2px;
                    }
                """
                )
        else:  # 系统消息（角色0）- 灰色
            bubble.setStyleSheet(
                """
                QLabel {
                    background-color: #F2F2F7;
                    color: #8E8E93;
                    border-radius: 18px;
                    padding: 10px 14px;
                    margin: 2px;
                }
            """
            )

        layout.addWidget(bubble)

        if self._role_id != 1:
            layout.addStretch(1)

    def update_text(self, text: str) -> None:
        """更新气泡文本"""
        self._text = text
        bubble = self.findChild(QLabel)
        if bubble:
            bubble_text = f"（说话人{self._role_id}）{text}"
            bubble.setText(bubble_text)

            # 重新计算宽度
            font_metrics = QFontMetrics(bubble.font())
            text_width = font_metrics.width(bubble_text)
            bubble_padding = 48

            min_width = max(60, text_width + bubble_padding)
            max_width = 450

            if text_width + bubble_padding > max_width:
                bubble.setWordWrap(True)
                bubble.setFixedWidth(max_width)
            else:
                bubble.setWordWrap(False)
                bubble.setFixedWidth(min_width)

    def set_complete(self) -> None:
        """标记为完成状态，更新样式"""
        if self._is_temporary:
            self._is_temporary = False
            bubble = self.findChild(QLabel)
            if bubble:
                if self._role_id == 1:
                    bubble.setStyleSheet(
                        """
                        QLabel {
                            background-color: #007AFF;
                            color: white;
                            border-radius: 18px;
                            padding: 10px 14px;
                            margin: 2px;
                        }
                    """
                    )
                elif self._role_id >= 2:
                    bubble.setStyleSheet(
                        """
                        QLabel {
                            background-color: #34C759;
                            color: white;
                            border-radius: 18px;
                            padding: 10px 14px;
                            margin: 2px;
                        }
                    """
                    )


class ChatDisplay(QScrollArea):
    """聊天显示区域，负责展示识别结果"""
    def __init__(self) -> None:
        super().__init__()
        self._current_temp_bubble: Optional[ChatBubble] = None
        self._current_role_id: int = 1  # 当前临时气泡的角色ID（从1开始）
        self._setup_ui()
        print("[ChatDisplay] Initialized.")

    def _setup_ui(self) -> None:
        """设置聊天显示UI"""
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        # 容器组件
        self._container = QWidget()
        self._layout = QVBoxLayout(self._container)
        self._layout.setSpacing(5)
        self._layout.setContentsMargins(10, 10, 10, 10)
        self._layout.addStretch(1)

        self.setWidget(self._container)

        # 样式
        self.setStyleSheet(
            """
            QScrollArea {
                background-color: white;
                border: 1px solid #E5E5EA;
                border-radius: 10px;
            }
            QScrollBar:vertical {
                background-color: #F2F2F7;
                width: 8px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background-color: #C7C7CC;
                border-radius: 4px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #AEAEB2;
            }
        """
        )

    def add_message(self, text: str, role_id: int) -> None:
        """添加完整消息"""
        if text.strip():
            print(f"[ChatDisplay] Adding final message for Role {role_id}: '{text.strip()}'")
            bubble = ChatBubble(text.strip(), role_id, is_temporary=False)
            # 插入到拉伸项之前
            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._auto_scroll()

    def update_temp_message(self, text: str, role_id: int) -> None:
        """更新临时消息（中间结果）"""
        if not text.strip():
            return

        # print(f"[ChatDisplay] Updating temp message for Role {role_id}: '{text.strip()}'")

        # 如果角色ID变化，完成当前临时消息并创建新的
        if self._current_temp_bubble is not None and self._current_role_id != role_id:
            print(f"[ChatDisplay] Role changed during temp message. Completing old bubble for Role {self._current_role_id}.")
            self.complete_temp_message(self._current_temp_bubble._text)  # type: ignore

        if self._current_temp_bubble is None or self._current_role_id != role_id:
            # 创建新的临时气泡
            print(f"[ChatDisplay] Creating new temp bubble for Role {role_id}.")
            self._current_role_id = role_id
            self._current_temp_bubble = ChatBubble(
                text.strip(),
                role_id,
                is_temporary=True
            )
            self._layout.insertWidget(
                self._layout.count() - 1,
                self._current_temp_bubble
            )
        else:
            # 更新现有临时气泡
            self._current_temp_bubble.update_text(text.strip())

        self._auto_scroll()

    def complete_temp_message(self, final_text: str) -> None:
        """完成临时消息（一句话结束）"""
        if self._current_temp_bubble is not None:
            if final_text.strip():
                print(f"[ChatDisplay] Completing temp message with text: '{final_text}'")
                # 添加标点符号
                if final_text[-1] not in '。，,.;；？！':
                    final_text += '。'

                self._current_temp_bubble.update_text(final_text)
                self._current_temp_bubble.set_complete()
            else:
                # 移除空气泡
                print("[ChatDisplay] Removing empty temp bubble.")
                self._layout.removeWidget(self._current_temp_bubble)
                self._current_temp_bubble.deleteLater()

            self._current_temp_bubble = None
            self._auto_scroll()
    
    # --- 新增: 清空显示区方法 ---
    def clear(self) -> None:
        """移除所有聊天气泡"""
        print("[ChatDisplay] Clearing all messages.")
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self._current_temp_bubble = None

    def clear_temp_message(self) -> None:
        """清除临时消息"""
        if self._current_temp_bubble is not None:
            print("[ChatDisplay] Clearing temporary message bubble.")
            self._layout.removeWidget(self._current_temp_bubble)
            self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None

    def add_system_message(self, text: str) -> None:
        """添加系统消息"""
        print(f"[ChatDisplay] Adding system message: '{text}'")
        system_label = QLabel(text)
        system_label.setAlignment(Qt.AlignCenter)
        system_label.setStyleSheet(
            """
            QLabel {
                color: #8E8E93;
                font-size: 12px;
                padding: 5px;
                background: transparent;
            }
        """
        )
        self._layout.insertWidget(self._layout.count() - 1, system_label)
        self._auto_scroll()

    def _auto_scroll(self) -> None:
        """自动滚动到底部"""
        QApplication.processEvents()
        self.verticalScrollBar().setValue(
            self.verticalScrollBar().maximum()
        )


class SpeechRecognitionApp(QWidget):
    """语音识别应用主窗口"""
    def __init__(self) -> None:
        super().__init__()
        print("[UI] Initializing SpeechRecognitionApp...")
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None  # 保存监听器引用
        self._signals = SignalEmitter()
        self._current_sentence = ""
        
        # --- 修改: 会话管理相关状态 ---
        self._sessions: Dict[str, Dict] = {}
        self._current_session_id: Optional[str] = None
        self._conversation_records: List[Tuple[str, int, str]] = []  # 当前会话的记录列表
        print("[UI] Session management variables initialized.")

        self._init_ui()
        self._connect_signals()
        self._setup_client()
        self._setup_waveform()

        # --- 新增: 启动时加载会话并创建新会话 ---
        self._load_sessions()
        self._create_new_session(is_initial=True)
        print("[UI] App initialization complete.")


    def _init_ui(self) -> None:
        """初始化UI（改造为左右布局，左侧会话列表，右侧主功能区）"""
        print("[UI] Initializing UI layout...")
        self.setWindowTitle("门诊医患对话数据采集（讯飞版）")
        self.setGeometry(200, 200, 1000, 700) # 适当加宽窗口
        self.setStyleSheet(
            """
            QWidget {
                background-color: #FFFFFF;
                font-family: '微软雅黑', 'Segoe UI', Arial, sans-serif;
            }
            """
        )

        # --- 改造: 主布局改为水平布局 ---
        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # --- 新增: 左侧会话面板 ---
        left_panel = QWidget()
        left_panel.setFixedWidth(220)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)

        session_title = QLabel("会话列表")
        session_title.setStyleSheet("font-size: 16px; font-weight: 600; color: #1D1D1F; padding: 5px 0;")
        
        self._session_list_widget = QListWidget()
        self._session_list_widget.setStyleSheet("""
            QListWidget {
                border: 1px solid #E5E5EA;
                border-radius: 10px;
                font-size: 13px;
            }
            QListWidget::item {
                padding: 10px;
            }
            QListWidget::item:selected {
                background-color: #007AFF;
                color: white;
                border-radius: 5px;
            }
        """)

        session_btn_layout = QHBoxLayout()
        self._new_session_btn = QPushButton("新建会话")
        self._delete_session_btn = QPushButton("删除会话")
        session_btn_layout.addWidget(self._new_session_btn)
        session_btn_layout.addWidget(self._delete_session_btn)

        left_layout.addWidget(session_title)
        left_layout.addWidget(self._session_list_widget)
        left_layout.addLayout(session_btn_layout)

        # --- 新增: 右侧主功能面板 ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(20)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # 顶部布局（标题 + 导出按钮）
        top_layout = QHBoxLayout()
        
        # 标题
        title = QLabel("门诊医患对话数据采集（带角色区分）")
        title.setAlignment(Qt.AlignLeft)
        title.setStyleSheet(
            """
            QLabel {
                font-size: 20px;
                font-weight: 600;
                color: #1D1D1F;
                background: transparent;
                padding: 15px 0;
            }
        """
        )
        top_layout.addWidget(title)

        # 右侧导出按钮
        top_layout.addStretch(1)
        self._export_btn = ExportButton("导出会话")
        self._export_btn.setEnabled(False)  # 初始禁用
        top_layout.addWidget(self._export_btn)

        right_layout.addLayout(top_layout)

        # 波形显示
        self._waveform_widget = pg.PlotWidget()
        self._setup_waveform_style()
        right_layout.addWidget(self._waveform_widget)

        # 聊天显示
        self._chat_display = ChatDisplay()
        right_layout.addWidget(self._chat_display)

        # 状态标签
        self._status_label = QLabel("准备就绪")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet(
            """
            QLabel {
                color: #8E8E93;
                font-size: 12px;
                background: transparent;
                padding: 5px;
            }
        """
        )
        right_layout.addWidget(self._status_label)

        # 控制按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)

        self._start_btn = ModernButton("开始录音", primary=True)
        btn_layout.addWidget(self._start_btn)

        btn_layout.addSpacing(15)

        self._stop_btn = ModernButton("停止录音", primary=False)
        self._stop_btn.setEnabled(False)
        btn_layout.addWidget(self._stop_btn)

        btn_layout.addStretch(1)
        right_layout.addLayout(btn_layout)

        # --- 组合主布局 ---
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)
        print("[UI] UI layout created successfully.")

    def _setup_waveform_style(self) -> None:
        """设置波形显示样式"""
        self._waveform_widget.setBackground('#FFFFFF')
        self._waveform_widget.setYRange(-1, 1)
        self._waveform_widget.setFixedHeight(80)

        # 移除坐标轴和装饰
        plot_item = self._waveform_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)

        self._waveform_widget.setMouseEnabled(x=False, y=False)

        # 样式
        self._waveform_widget.setStyleSheet(
            """
            QWidget {
                border: 1px solid #E5E5EA;
                border-radius: 8px;
                background-color: #FFFFFF;
            }
        """
        )
        print("[UI] Waveform plot style configured.")

    def _setup_waveform(self) -> None:
        """初始化波形显示"""
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._waveform_line = self._waveform_widget.plot(
            self._waveform_data,
            pen=pg.mkPen('#007AFF', width=1.5)
        )
        self._recorder.set_waveform_callback(self._update_waveform)
        print("[UI] Waveform plot initialized and callback set.")

    def _update_waveform(self, data: np.ndarray) -> None:
        """更新波形显示"""
        self._waveform_line.setData(data)

    def _connect_signals(self) -> None:
        """连接所有信号与槽"""
        print("[UI] Connecting signals to slots...")
        # ASR 信号
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.begin_signal.connect(self._on_sentence_begin)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)

        # UI 控件信号
        self._start_btn.clicked.connect(self._start_recognition)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._export_btn.clicked.connect(self._export_conversation)
        
        # --- 新增: 会话功能按钮信号 ---
        self._new_session_btn.clicked.connect(self._create_new_session)
        self._delete_session_btn.clicked.connect(self._delete_selected_session)
        self._session_list_widget.currentItemChanged.connect(self._on_session_selection_changed)
        print("[UI] All signals connected.")


    def _setup_client(self) -> None:
        """初始化讯飞RTASR客户端"""
        print("[UI] Setting up RtasrClient...")
        ts = str(int(time.time()))
        base_string = APP_ID + ts
        md5_str = hashlib.md5(base_string.encode('utf-8')).hexdigest()
        hmac_code = hmac.new(
            API_KEY.encode('utf-8'),
            md5_str.encode('utf-8'),
            hashlib.sha1
        ).digest()
        sign = base64.b64encode(hmac_code).decode('utf-8')
        
        try:
            if not APP_ID or not API_KEY:
                raise ValueError("请配置APP_ID和API_KEY")
            
            self._listener = AsrListener(self._signals)
            
            self._client = RtasrClient(
                app_id=APP_ID,
                api_key=API_KEY,
                role_type=2,
                pd="medical",
                vad_mdn=1000,
                lang="cn"
            )
            self._client.callback = self._listener
            print("[UI] RtasrClient created and configured successfully.")
            self._update_status("初始化完成")

        except Exception as e:
            error_msg = f"初始化失败: {str(e)}"
            print(f"[UI] ERROR: {error_msg}")
            self._update_status(error_msg)

    def _start_recognition(self) -> None:
        """开始识别"""
        print("[UI] Start button clicked.")
        if not self._client or not self._listener:
            msg = "识别器或监听器未初始化"
            print(f"[UI] ERROR: {msg}")
            self._update_status(msg)
            return

        try:
            # --- 修改: 清空当前会话的内存记录，而不是全局记录 ---
            print("[UI] Clearing current session records and chat display for new recording.")
            self._conversation_records.clear()
            self._chat_display.clear() # 清空显示区
            
            success, message = self._recorder.start(self._client, self._listener)

            if success:
                print("[UI] Recorder started successfully. Updating UI state.")
                self._start_btn.setEnabled(False)
                self._stop_btn.setEnabled(True)
                self._export_btn.setEnabled(False)
                self._session_list_widget.setEnabled(False) # 录音时禁用会话切换
                self._update_status(message)
            else:
                print(f"[UI] Recorder failed to start: {message}")
                self._update_status(message)

        except Exception as e:
            error_msg = f"启动失败: {str(e)}"
            print(f"[UI] ERROR: {error_msg}")
            self._update_status(error_msg)

    def _stop_recognition(self, from_error: bool = False) -> None:
        """停止识别"""
        if not from_error:
            print("[UI] Stop button clicked.")
        else:
            print("[UI] Stopping recognition due to an error.")
        try:
            self._recorder.stop()
            print("[UI] Updating UI state after stopping.")
            self._start_btn.setEnabled(True)
            self._stop_btn.setEnabled(False)
            self._session_list_widget.setEnabled(True) # 恢复会话切换
            
            if not from_error:
                self._update_status("已停止")

            # --- 修改: 停止后保存当前会话 ---
            self._save_current_session()
            
            if len(self._conversation_records) > 0:
                print("[UI] Enabling export button as records exist.")
                self._export_btn.setEnabled(True)

        except Exception as e:
            error_msg = f"停止失败: {str(e)}"
            print(f"[UI] ERROR: {error_msg}")
            self._update_status(error_msg)

    # --- 以下是 ASR 事件处理槽函数 ---

    def _on_recognition_start(self, _: dict) -> None:
        print("[UI] Handling start_signal.")
        self._chat_display.add_system_message("开始识别")
        self._current_sentence = ""

    def _on_sentence_begin(self, _: dict) -> None:
        print("[UI] Handling begin_signal.")
        self._current_sentence = ""
        self._chat_display.clear_temp_message()

    def _on_result_change(self, current_text: str, role_id: int) -> None:
        """处理中间结果：更新临时气泡"""
        # print(f"[UI] Handling change_signal: Role={role_id}, Text='{current_text}'") # Optional: very verbose
        if current_text.strip():
            self._chat_display.update_temp_message(current_text, role_id)

    def _on_sentence_end(self, full_sentence: str, role_id: int) -> None:
        """处理最终结果：完成临时气泡"""
        print(f"[UI] Handling end_signal: Role={role_id}, Text='{full_sentence}'")
        if full_sentence.strip():
            self._chat_display.complete_temp_message(full_sentence)
        else:
            self._chat_display.clear_temp_message()

    def _on_recognition_complete(self, _: dict) -> None:
        print("[UI] Handling complete_signal. Stopping recognition automatically.")
        self._chat_display.add_system_message("识别完成")
        self._stop_recognition() # 识别完成时自动停止

    def _on_recognition_error(self, response: dict) -> None:
        error_msg = response.get('message', '未知错误')
        print(f"[UI] Handling error_signal: {error_msg}")
        self._chat_display.add_system_message(f"识别失败: {error_msg}")
        self._stop_recognition(from_error=True) # 出错时自动停止
        self._chat_display.clear_temp_message()

    def _update_status(self, message: str) -> None:
        """更新状态显示"""
        self._status_label.setText(message)
        print(f"[UI Status] {message}")

    # --- 以下是新增和修改的会话管理核心方法 ---

    def _load_sessions(self) -> None:
        """从 JSON 文件加载会话列表"""
        print(f"[Session] Attempting to load sessions from {SESSIONS_FILE}...")
        try:
            if os.path.exists(SESSIONS_FILE):
                with open(SESSIONS_FILE, 'r', encoding='utf-8') as f:
                    self._sessions = json.load(f)
                print(f"[Session] Successfully loaded {len(self._sessions)} sessions.")
            else:
                print(f"[Session] Sessions file not found. Starting with an empty session list.")
                self._sessions = {}
        except (json.JSONDecodeError, FileNotFoundError) as e:
            print(f"[Session] ERROR loading sessions: {e}. Initializing with an empty session list.")
            self._sessions = {} # 如果文件不存在或格式错误，则初始化为空
        self._populate_session_list()
        self._update_status(f"已加载 {len(self._sessions)} 个历史会话")

    def _save_sessions(self) -> None:
        """将所有会话数据保存到 JSON 文件"""
        print(f"[Session] Saving {len(self._sessions)} sessions to {SESSIONS_FILE}...")
        try:
            with open(SESSIONS_FILE, 'w', encoding='utf-8') as f:
                json.dump(self._sessions, f, ensure_ascii=False, indent=4)
            print("[Session] Sessions saved successfully.")
        except Exception as e:
            print(f"[Session] ERROR saving sessions: {e}")

    def _populate_session_list(self) -> None:
        """根据 self._sessions 字典刷新左侧列表"""
        print("[UI] Populating session list widget...")
        self._session_list_widget.blockSignals(True) # 避免刷新时触发切换事件
        self._session_list_widget.clear()
        
        # 按创建时间降序排序
        sorted_sessions = sorted(
            self._sessions.items(), 
            key=lambda item: item[1].get('created_at', ''), 
            reverse=True
        )

        for session_id, session_data in sorted_sessions:
            created_at = session_data.get('created_at', '未知时间')
            item_text = datetime.datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%d %H:%M")
            list_item = QListWidgetItem(f"会话: {item_text}")
            list_item.setData(Qt.UserRole, session_id) # 关键：将ID存入item
            self._session_list_widget.addItem(list_item)
            
        self._session_list_widget.blockSignals(False)
        print(f"[UI] Session list populated with {len(sorted_sessions)} items.")

    def _create_new_session(self, is_initial: bool = False) -> None:
        """创建一个新的会话"""
        if is_initial:
            print("[Session] Creating initial new session on startup.")
        else:
            print("[Session] 'New Session' button clicked. Creating new session.")
            self._save_current_session() # 创建前保存一下上一个会话

        session_id = f"session_{int(time.time())}"
        created_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[Session] New session created with ID: {session_id} at {created_at}")

        self._sessions[session_id] = {
            "created_at": created_at,
            "records": []
        }
        self._current_session_id = session_id
        self._conversation_records = self._sessions[session_id]["records"]
        
        self._populate_session_list()

        # 自动选中新创建的会话
        for i in range(self._session_list_widget.count()):
            item = self._session_list_widget.item(i)
            if item.data(Qt.UserRole) == session_id:
                item.setSelected(True)
                self._session_list_widget.setCurrentItem(item)
                print(f"[UI] Automatically selected new session in the list.")
                break
        
        self._chat_display.clear()
        self._chat_display.add_system_message(f"新会话已创建: {created_at}")
        self._update_status("准备开始新会话录音")
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._export_btn.setEnabled(False)

    def _delete_selected_session(self) -> None:
        """删除当前选中的会话"""
        print("[UI] 'Delete Session' button clicked.")
        current_item = self._session_list_widget.currentItem()
        if not current_item:
            print("[UI] No session selected for deletion.")
            QMessageBox.warning(self, "提示", "请先选择一个要删除的会话。")
            return

        session_id_to_delete = current_item.data(Qt.UserRole)
        session_info = self._sessions[session_id_to_delete]['created_at']
        print(f"[Session] Requesting confirmation to delete session ID: {session_id_to_delete} ({session_info})")

        reply = QMessageBox.question(self, "确认删除", f"确定要删除会话 ({session_info}) 吗？\n此操作不可恢复。",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

        if reply == QMessageBox.Yes:
            print(f"[Session] User confirmed deletion. Deleting session {session_id_to_delete}.")
            del self._sessions[session_id_to_delete]
            self._save_sessions()
            self._populate_session_list()

            # 如果删除的是当前活动会话，则创建一个新会话
            if session_id_to_delete == self._current_session_id:
                print("[Session] Deleted the active session. Creating a new one.")
                self._create_new_session()
            else:
                # 否则，选中列表的第一个
                if self._session_list_widget.count() > 0:
                    print("[UI] Setting selection to the first item in the list after deletion.")
                    self._session_list_widget.setCurrentRow(0)
                else: # 如果列表空了，就新建一个
                    print("[Session] Session list is empty after deletion. Creating a new one.")
                    self._create_new_session()
        else:
            print("[Session] User cancelled deletion.")

    def _on_session_selection_changed(self, current_item: QListWidgetItem, previous_item: QListWidgetItem) -> None:
        """当在左侧列表切换会话时触发"""
        if not current_item:
            return

        if previous_item:
            print("[Session] Selection changed. Saving previous session...")
            self._save_current_session() # 切换走之前保存

        session_id = current_item.data(Qt.UserRole)
        if session_id == self._current_session_id:
            return # Avoid redundant reloads
        
        print(f"[UI] Session selection changed to ID: {session_id}")
        self._current_session_id = session_id
        # 加载选中会话的记录
        self._conversation_records = self._sessions.get(session_id, {}).get("records", [])
        print(f"[Session] Loaded {len(self._conversation_records)} records for the selected session.")
        
        # 刷新右侧显示区
        self._display_session_records()

        # 查看历史会话时，更新UI状态
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._export_btn.setEnabled(len(self._conversation_records) > 0)
        self._update_status(f"查看历史会话: {self._sessions[session_id]['created_at']}")

    def _display_session_records(self) -> None:
        """用当前会话记录刷新聊天显示区"""
        print("[UI] Displaying records for the current session.")
        self._chat_display.clear()
        if not self._conversation_records:
            print("[UI] No records to display for this session.")
            return

        for timestamp, role_id_or_name, text in self._conversation_records:
            # 兼容旧格式
            role_id = 0
            if isinstance(role_id_or_name, int):
                role_id = role_id_or_name
            elif isinstance(role_id_or_name, str) and role_id_or_name.startswith("说话人"):
                try:
                    role_id = int(role_id_or_name.replace("说话人", ""))
                except ValueError:
                    role_id = 0 # 解析失败按系统消息处理

            if text.startswith("==="):
                 self._chat_display.add_system_message(f"[{timestamp}] {text}")
            else:
                self._chat_display.add_message(text, role_id)
        print(f"[UI] Finished displaying {len(self._conversation_records)} records.")
    
    def _save_current_session(self) -> None:
        """如果当前会话有记录，就保存它"""
        if self._current_session_id and self._current_session_id in self._sessions:
             # 直接修改 self._sessions 里的引用，因为 self._conversation_records 就是指向它的
            print(f"[Session] Saving {len(self._conversation_records)} records for session {self._current_session_id}.")
            self._save_sessions()

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        """新增一条记录到当前会话的内存列表中"""
        # 注意：这里不再转换角色名称，直接存ID，导出时再转换
        self._conversation_records.append((timestamp, role_id, text))
        print(f"[Session] Record added: {timestamp} | Role={role_id} | Text='{text}'")

    def _export_conversation(self) -> None:
        """导出会话记录为TXT文件"""
        print("[UI] 'Export Session' button clicked.")
        if not self._conversation_records:
            msg = "当前会话无记录可导出"
            print(f"[UI] {msg}")
            self._chat_display.add_system_message(msg)
            return

        # 弹出文件保存对话框
        default_filename = f"医患对话记录_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出会话记录",
            default_filename,
            "Text Files (*.txt);;All Files (*)"
        )

        if not file_path:
            print("[UI] Export cancelled by user.")
            return  # 用户取消保存

        print(f"[Export] Attempting to export conversation to: {file_path}")
        try:
            # 写入文件（格式：时间戳 | 角色 | 内容）
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=== 门诊医患对话记录 ===\n")
                f.write(f"创建时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"记录条数：{len(self._conversation_records)}\n")
                f.write("=" * 50 + "\n\n")
                
                # 写入每条记录
                for idx, (timestamp, role_id, text) in enumerate(self._conversation_records, 1):
                    # 导出时将角色ID转换为可读名称
                    role_name = "系统" if role_id == 0 else f"说话人{role_id}"
                    f.write(f"{idx:03d}. [{timestamp}] {role_name}：{text}\n")
                
                f.write("\n" + "=" * 50 + "\n")
                f.write("导出完成\n")

            # 显示导出成功消息
            success_msg = f"会话记录已导出至：\n{file_path}"
            self._chat_display.add_system_message(success_msg)
            print(f"[Export] {success_msg}")

        except Exception as e:
            error_msg = f"导出失败：{str(e)}"
            self._chat_display.add_system_message(error_msg)
            print(f"[Export] ERROR: {error_msg}")

    def closeEvent(self, event) -> None:
        """窗口关闭事件"""
        print("[UI] Close event triggered. Saving session and stopping recognition.")
        self._save_current_session() # 关闭前最后保存一次
        self._stop_recognition()
        event.accept()


def main() -> None:
    print("[Main] Starting application...")
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    window = SpeechRecognitionApp()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()