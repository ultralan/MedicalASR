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
    QMessageBox,
    QSplitter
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

# 讯飞配置
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')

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
SESSION_FILE = "sessions.json" # 会话记录文件名


# ==============================================================================
# 新增：会话数据管理器
# ==============================================================================
class SessionManager:
    """处理会话数据的加载和保存"""

    def __init__(self, filepath: str = SESSION_FILE):
        self._filepath = filepath
        self._sessions: Dict[str, List[Tuple[str, int, str]]] = {}
        self.load_sessions()

    def load_sessions(self) -> None:
        """从JSON文件加载所有会话"""
        try:
            if os.path.exists(self._filepath):
                with open(self._filepath, 'r', encoding='utf-8') as f:
                    self._sessions = json.load(f)
            else:
                self._sessions = {}
        except (json.JSONDecodeError, IOError) as e:
            print(f"加载会话文件失败: {e}")
            self._sessions = {}

    def save_sessions(self) -> None:
        """将所有会话保存到JSON文件"""
        try:
            with open(self._filepath, 'w', encoding='utf-8') as f:
                json.dump(self._sessions, f, ensure_ascii=False, indent=4)
        except IOError as e:
            print(f"保存会话文件失败: {e}")

    def get_sessions(self) -> Dict[str, List[Tuple[str, int, str]]]:
        """获取所有会话"""
        return self._sessions

    def get_session(self, session_id: str) -> List[Tuple[str, int, str]]:
        """获取指定ID的会话数据"""
        return self._sessions.get(session_id, [])

    def update_session(self, session_id: str, data: List[Tuple[str, int, str]]) -> None:
        """更新或添加一个会话"""
        self._sessions[session_id] = data

    def delete_session(self, session_id: str) -> None:
        """删除一个会话"""
        if session_id in self._sessions:
            del self._sessions[session_id]

# ==============================================================================
# 以下是您原有的代码，未做任何修改
# ==============================================================================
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

    def chunk(self, chunk: str, **kwargs) -> None:
        """处理每个识别片段，适配实际返回的数据格式"""
        try:
            data = json.loads(chunk)
            
            # 1. 处理错误信息（服务端异常）
            if "code" in data and data["code"] != 0:
                error_msg = data.get("message", "未知错误")
                self._signals.error_signal.emit({"message": error_msg})
                self._signals.status_signal.emit(f"错误: {error_msg}")
                return
            
            # 2. 处理识别开始状态（ls为true表示会话开始）
            if "ls" in data and data["ls"] is True:
                self._signals.start_signal.emit(data)
                self._signals.status_signal.emit("开始识别")
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()  # 清空segment结束状态
                self._current_role = 1  # 重置角色
                # 发送会话开始记录
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._signals.new_message_signal.emit("=== 会话开始 ===", 0, start_time)
                print("识别会话开始，重置所有状态")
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
                    return  # 空文本不处理
                
                # 3.4 确定当前角色ID（取第一个非0值，无则用上次角色ID）
                current_role = self._current_role  # 默认用上次角色
                for rl in role_ids:
                    if rl != 0:
                        current_role = rl
                        self._current_role = rl  # 更新当前角色
                        break
                
                # 获取当前时间戳（用于会话记录）
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                # 3.5 按结果类型发射信号
                if result_type == "1":
                    # 中间结果：实时更新UI临时气泡
                    self._signals.change_signal.emit(full_text, current_role)
                    print(f"发射中间结果：{full_text}（角色{current_role}）")
                
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    # 最终结果：固定UI气泡+记录会话
                    self._signals.end_signal.emit(full_text, current_role)
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id
                    self._segment_ended[seg_id] = True  # 标记该segment已结束
                    # 发射会话记录信号（包含时间戳）
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                    print(f"发射最终结果：{full_text}（角色{current_role}，时间：{current_time}）")
                
                elif result_type == "0" and self._segment_ended[seg_id]:
                    # 重复的最终结果，忽略不处理
                    print(f"忽略重复的最终结果：{full_text}（segment {seg_id} 已结束）")
                
                elif result_type == "2":
                    # 识别结束：通知UI+记录会话结束
                    self._signals.complete_signal.emit(data)
                    self._signals.status_signal.emit("识别完成")
                    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self._signals.new_message_signal.emit("=== 会话结束 ===", 0, end_time)
                    print("发射识别结束信号")
                
                else:
                    print(f"未知的结果类型: {result_type}")

        except json.JSONDecodeError as e:
            err_msg = f"JSON解析错误: {str(e)}, 原始数据: {chunk[:100]}"
            print(err_msg)
            self._signals.error_signal.emit({"message": err_msg})
        except Exception as e:
            err_msg = f"解析错误: {str(e)}"
            print(err_msg)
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

    def set_waveform_callback(
        self,
        callback: Callable[[np.ndarray], None]
    ) -> None:
        self._data_callback = callback

    def start(
        self,
        client: RtasrClient,
        listener: AsrListener  # 传入AsrListener实例
    ) -> Tuple[bool, str]:
        try:
            self._client = client
            self._listener = listener  # 保存listener引用
            self._is_recording = True
            self._last_send_time = time.time()  # 初始化发送时间

            self._pyaudio = pyaudio.PyAudio()
            self._stream = self._pyaudio.open(
                format=AUDIO_FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )

            # 启动识别生成器（获取讯飞返回的结果）
            self._generator = client.stream(self._stream)
            
            # 启动录音线程
            self._thread = threading.Thread(
                target=self._record_loop,
                daemon=True
            )
            self._thread.start()

            # 启动结果处理线程（将结果传给listener）
            self._result_thread = threading.Thread(
                target=self._process_results,
                daemon=True
            )
            self._result_thread.start()

            device_info = self._pyaudio.get_default_input_device_info()
            device_name = device_info.get('name', '未知设备')

            return True, f"录音开始 - 设备: {device_name}"

        except Exception as e:
            return False, f"录音启动失败: {str(e)}"

    def _record_loop(self) -> None:
        """音频录制循环，负责采集并更新波形，控制发送频率"""
        try:
            while self._is_recording and self._stream and self._stream.is_active():
                # 检查超时
                current_time = time.time()
                if current_time - self._last_send_time > UPLOAD_TIMEOUT:
                    error_msg = f"音频上传超时（超过{UPLOAD_TIMEOUT}秒）"
                    print(error_msg)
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

        except Exception as e:
            print(f"录音错误: {e}")
            # 发送错误信号
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"录音错误: {str(e)}"})

    def _process_results(self) -> None:
        """处理识别结果：将结果传给AsrListener的chunk方法"""
        if not self._generator or not self._listener:
            return
            
        try:
            # 遍历生成器，获取讯飞返回的每一条识别结果
            for result in self._generator:
                if not self._is_recording:
                    break
                # 调用listener的chunk方法，传递识别结果
                if result:
                    self._listener.chunk(result)
                time.sleep(0.001)
        except Exception as e:
            print(f"处理结果错误: {e}")
            # 错误时发射信号
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"处理结果错误: {str(e)}"})

    def stop(self) -> None:
        """停止录音和识别，发送结束标识"""
        self._is_recording = False

        # 发送结束标识
        try:
            if self._client and hasattr(self._client, 'send'):
                end_signal = json.dumps({"end": True}).encode('utf-8')
                self._client.send(end_signal)  # 发送结束标志
                print("已发送结束标识")
        except Exception as e:
            print(f"发送结束标识错误: {e}")

        # 等待线程结束
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            
        if hasattr(self, '_result_thread') and self._result_thread and self._result_thread.is_alive():
            self._result_thread.join(timeout=1.0)

        # 关闭音频流
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()

        if self._pyaudio:
            self._pyaudio.terminate()

        print("录音停止")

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
            print(f"添加完整消息到UI: {text}（角色{role_id}）")  # 调试信息
            bubble = ChatBubble(text.strip(), role_id, is_temporary=False)
            # 插入到拉伸项之前
            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._auto_scroll()

    def update_temp_message(self, text: str, role_id: int) -> None:
        """更新临时消息（中间结果）"""
        if not text.strip():
            return

        print(f"更新临时消息到UI: {text}（角色{role_id}）")  # 调试信息

        # 如果角色ID变化，完成当前临时消息并创建新的
        if self._current_temp_bubble is not None and self._current_role_id != role_id:
            self.complete_temp_message(self._current_temp_bubble._text)  # type: ignore

        if self._current_temp_bubble is None or self._current_role_id != role_id:
            # 创建新的临时气泡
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
                print(f"完成临时消息: {final_text}")  # 调试信息
                # 添加标点符号
                if final_text[-1] not in '。，,.;；？！':
                    final_text += '。'

                self._current_temp_bubble.update_text(final_text)
                self._current_temp_bubble.set_complete()
            else:
                # 移除空气泡
                self._layout.removeWidget(self._current_temp_bubble)
                self._current_temp_bubble.deleteLater()

            self._current_temp_bubble = None
            self._auto_scroll()

    def clear_temp_message(self) -> None:
        """清除临时消息"""
        if self._current_temp_bubble is not None:
            self._layout.removeWidget(self._current_temp_bubble)
            self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None

    def add_system_message(self, text: str) -> None:
        """添加系统消息"""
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

    def clear_all_messages(self) -> None:
        """清空所有聊天气泡"""
        # 移除除了最后一个拉伸项之外的所有小部件
        while self._layout.count() > 1:
            widget = self._layout.takeAt(0).widget()
            if widget:
                widget.deleteLater()
        self._current_temp_bubble = None

    def _auto_scroll(self) -> None:
        """自动滚动到底部"""
        QApplication.processEvents()
        self.verticalScrollBar().setValue(
            self.verticalScrollBar().maximum()
        )

# ==============================================================================
# 修改后的主应用类
# ==============================================================================
class SpeechRecognitionApp(QWidget):
    """语音识别应用主窗口"""
    def __init__(self) -> None:
        super().__init__()
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None  # 保存监听器引用
        self._signals = SignalEmitter()
        self._current_sentence = ""
        self._conversation_records: List[Tuple[str, int, str]] = []  # 当前会话记录列表

        # 新增：会话管理
        self._session_manager = SessionManager()
        self._current_session_id: Optional[str] = None

        self._init_ui()
        self._connect_signals()
        self._setup_client()
        self._setup_waveform()
        self._setup_sessions() # 新增：初始化会话逻辑

    def _init_ui(self) -> None:
        """初始化UI（重构为左右布局）"""
        self.setWindowTitle("门诊医患对话数据采集（讯飞版）")
        self.setGeometry(200, 200, 1000, 700) # 适当增加宽度
        self.setStyleSheet(
            """
            QWidget {
                background-color: #FFFFFF;
                font-family: '微软雅黑', 'Segoe UI', Arial, sans-serif;
            }
        """
        )

        # 整体水平布局
        app_layout = QHBoxLayout(self)
        app_layout.setContentsMargins(0, 0, 0, 0)
        app_layout.setSpacing(0)

        # --- 新增：左侧会话面板 ---
        session_panel = QWidget()
        session_panel.setFixedWidth(220)
        session_panel.setStyleSheet("""
            QWidget {
                background-color: #F2F2F7;
                border-right: 1px solid #E5E5EA;
            }
        """)
        session_layout = QVBoxLayout(session_panel)
        session_layout.setContentsMargins(10, 15, 10, 10)
        session_layout.setSpacing(10)

        session_title = QLabel("会话列表")
        session_title.setStyleSheet("""
            QLabel {
                font-size: 16px;
                font-weight: 600;
                color: #1D1D1F;
                border: none;
                background: transparent;
                padding-bottom: 5px;
            }
        """)
        session_layout.addWidget(session_title)

        self._session_list = QListWidget()
        self._session_list.setStyleSheet("""
            QListWidget {
                border-radius: 8px;
                border: 1px solid #E5E5EA;
                background-color: white;
                font-size: 13px;
            }
            QListWidget::item {
                padding: 8px 10px;
            }
            QListWidget::item:selected {
                background-color: #007AFF;
                color: white;
                border-radius: 5px;
            }
        """)
        session_layout.addWidget(self._session_list)

        session_btn_layout = QHBoxLayout()
        self._new_session_btn = QPushButton("新增")
        self._delete_session_btn = QPushButton("删除")
        style = """
            QPushButton {
                background-color: #E5E5EA;
                color: #1D1D1F;
                border: none;
                border-radius: 8px;
                padding: 8px;
                font-size: 13px;
                font-weight: 500;
            }
            QPushButton:hover { background-color: #DCDCE0; }
            QPushButton:pressed { background-color: #D1D1D6; }
        """
        self._new_session_btn.setStyleSheet(style)
        self._delete_session_btn.setStyleSheet(style)
        session_btn_layout.addWidget(self._new_session_btn)
        session_btn_layout.addWidget(self._delete_session_btn)
        session_layout.addLayout(session_btn_layout)

        # --- 右侧主面板 ---
        main_panel = QWidget()
        main_layout = QVBoxLayout(main_panel)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # 顶部布局（标题 + 导出按钮）
        top_layout = QHBoxLayout()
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
        top_layout.addStretch(1)
        self._export_btn = ExportButton("导出会话")
        self._export_btn.clicked.connect(self._export_conversation)
        self._export_btn.setEnabled(False)
        top_layout.addWidget(self._export_btn)
        main_layout.addLayout(top_layout)

        # 波形显示
        self._waveform_widget = pg.PlotWidget()
        self._setup_waveform_style()
        main_layout.addWidget(self._waveform_widget)

        # 聊天显示
        self._chat_display = ChatDisplay()
        main_layout.addWidget(self._chat_display)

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
        main_layout.addWidget(self._status_label)

        # 控制按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        self._start_btn = ModernButton("开始录音", primary=True)
        self._start_btn.clicked.connect(self._start_recognition)
        btn_layout.addWidget(self._start_btn)
        btn_layout.addSpacing(15)
        self._stop_btn = ModernButton("停止录音", primary=False)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._stop_btn.setEnabled(False)
        btn_layout.addWidget(self._stop_btn)
        btn_layout.addStretch(1)
        main_layout.addLayout(btn_layout)
        
        # 使用 QSplitter 连接左右面板
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(session_panel)
        splitter.addWidget(main_panel)
        splitter.setSizes([220, 780]) # 设置初始大小比例
        splitter.setHandleWidth(1)
        app_layout.addWidget(splitter)
        
    def _setup_waveform_style(self) -> None:
        """设置波形显示样式"""
        self._waveform_widget.setBackground('#FFFFFF')
        self._waveform_widget.setYRange(-1, 1)
        self._waveform_widget.setFixedHeight(80)
        plot_item = self._waveform_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)
        self._waveform_widget.setMouseEnabled(x=False, y=False)
        self._waveform_widget.setStyleSheet(
            """
            QWidget {
                border: 1px solid #E5E5EA;
                border-radius: 8px;
                background-color: #FFFFFF;
            }
        """
        )

    def _setup_waveform(self) -> None:
        """初始化波形显示"""
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._waveform_line = self._waveform_widget.plot(
            self._waveform_data,
            pen=pg.mkPen('#007AFF', width=1.5)
        )
        self._recorder.set_waveform_callback(self._update_waveform)

    def _update_waveform(self, data: np.ndarray) -> None:
        """更新波形显示"""
        self._waveform_line.setData(data)

    def _connect_signals(self) -> None:
        """连接信号与槽"""
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.begin_signal.connect(self._on_sentence_begin)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)

    def _setup_client(self) -> None:
        """初始化讯飞RTASR客户端"""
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

            self._update_status("初始化完成")
        except Exception as e:
            self._update_status(f"初始化失败: {str(e)}")

    # ==========================================================================
    # 新增与修改的会话管理方法
    # ==========================================================================
    def _setup_sessions(self) -> None:
        """设置会话相关的UI和逻辑"""
        self._new_session_btn.clicked.connect(self._on_new_session)
        self._delete_session_btn.clicked.connect(self._on_delete_session)
        self._session_list.currentItemChanged.connect(self._on_session_selected)
        self._load_sessions_to_ui()

    def _load_sessions_to_ui(self) -> None:
        """从管理器加载会话并更新UI列表"""
        self._session_list.blockSignals(True)
        self._session_list.clear()
        sessions = self._session_manager.get_sessions()
        sorted_sessions = sorted(sessions.keys(), reverse=True) # 按时间倒序
        for session_id in sorted_sessions:
            self._session_list.addItem(session_id)

        # 默认选中第一个
        if self._session_list.count() > 0:
            self._session_list.setCurrentRow(0)
            self._current_session_id = self._session_list.currentItem().text()
            self._populate_chat_from_records()
        else:
            # 如果没有历史会话，则自动创建一个新会话
            self._on_new_session()
        self._session_list.blockSignals(False)
        self._update_export_button_state()

    def _on_new_session(self) -> None:
        """处理新增会话按钮点击事件"""
        self._stop_recognition() # 如果正在录音，则停止
        self._save_current_session() # 保存上一个会话的数据

        # 创建新会话
        session_id = f"会话_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self._current_session_id = session_id
        self._conversation_records = []
        self._session_manager.update_session(session_id, self._conversation_records)
        
        # 更新UI
        self._session_list.blockSignals(True)
        self._session_list.insertItem(0, session_id)
        self._session_list.setCurrentRow(0)
        self._session_list.blockSignals(False)

        self._chat_display.clear_all_messages()
        self._chat_display.add_system_message(f"已创建新会话: {session_id}")
        self._update_export_button_state()
        print(f"新会话已创建: {session_id}")
        
    def _on_delete_session(self) -> None:
        """处理删除会话按钮点击事件"""
        current_item = self._session_list.currentItem()
        if not current_item:
            return
        
        session_id = current_item.text()
        reply = QMessageBox.question(self, '确认删除', f"确定要删除会话“{session_id}”吗？\n此操作不可恢复。",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        
        if reply == QMessageBox.Yes:
            self._stop_recognition()
            row = self._session_list.row(current_item)
            self._session_list.takeItem(row)
            self._session_manager.delete_session(session_id)
            
            # 如果删除的是当前会话，则清空
            if session_id == self._current_session_id:
                self._current_session_id = None
                self._conversation_records = []
                self._chat_display.clear_all_messages()
            
            # 自动选择一个新项目，或创建新会话
            if self._session_list.count() > 0:
                 self._session_list.setCurrentRow(0)
            else:
                self._on_new_session()
            print(f"会话已删除: {session_id}")


    def _on_session_selected(self, current_item, previous_item) -> None:
        """处理会话列表选择变化事件"""
        # 保存之前会话的数据
        if previous_item:
            prev_session_id = previous_item.text()
            if prev_session_id in self._session_manager.get_sessions():
                self._save_session_by_id(prev_session_id, self._conversation_records)

        # 加载新会话的数据
        if current_item:
            self._stop_recognition()
            new_session_id = current_item.text()
            self._current_session_id = new_session_id
            self._conversation_records = self._session_manager.get_session(new_session_id)
            self._populate_chat_from_records()
            print(f"已切换到会话: {new_session_id}")
        
        self._update_export_button_state()
            
    def _populate_chat_from_records(self) -> None:
        """根据当前会话记录填充聊天窗口"""
        self._chat_display.clear_all_messages()
        if not self._conversation_records:
            self._chat_display.add_system_message("这是一个空会话，点击“开始录音”进行采集。")
            return

        for timestamp, role, text in self._conversation_records:
            # 根据保存的格式转换回 role_id
            # 假设 "说话人1" -> 1, "系统" -> 0
            if isinstance(role, str):
                if role.startswith("说话人"):
                    try:
                        role_id = int(role[3:])
                    except ValueError:
                        role_id = 1 # 默认值
                else: # 系统消息
                    role_id = 0
            else: # 如果已经是数字ID
                role_id = role

            if text == "=== 会话开始 ===" or text == "=== 会话结束 ===":
                 self._chat_display.add_system_message(f"[{timestamp}] {text}")
            else:
                 self._chat_display.add_message(text, role_id)
    
    def _save_current_session(self) -> None:
        """保存当前会话的数据"""
        if self._current_session_id:
            self._session_manager.update_session(self._current_session_id, self._conversation_records)
            print(f"会话已保存: {self._current_session_id}")

    def _save_session_by_id(self, session_id: str, data: list) -> None:
        """根据ID保存指定会话的数据"""
        self._session_manager.update_session(session_id, data)
        print(f"后台保存会话: {session_id}")

    def _update_export_button_state(self) -> None:
        """根据当前会话记录更新导出按钮状态"""
        if self._conversation_records and len(self._conversation_records) > 2: # 至少有一条有效记录
            self._export_btn.setEnabled(True)
        else:
            self._export_btn.setEnabled(False)

    def _start_recognition(self) -> None:
        """开始识别"""
        if not self._client or not self._listener:
            self._update_status("识别器或监听器未初始化")
            return
            
        if not self._current_session_id:
            self._on_new_session()
            if not self._current_session_id:
                self._update_status("无法创建新会话，无法开始录音。")
                return

        try:
            # 清空当前会话的旧记录，准备开始新的录制
            self._conversation_records.clear()
            self._chat_display.clear_all_messages()
            
            success, message = self._recorder.start(self._client, self._listener)

            if success:
                self._start_btn.setEnabled(False)
                self._stop_btn.setEnabled(True)
                self._update_status(message)
                # 禁用会话切换
                self._session_list.setEnabled(False)
                self._new_session_btn.setEnabled(False)
                self._delete_session_btn.setEnabled(False)
            else:
                self._update_status(message)

        except Exception as e:
            self._update_status(f"启动失败: {str(e)}")

    def _stop_recognition(self) -> None:
        """停止识别"""
        try:
            self._recorder.stop()
            self._start_btn.setEnabled(True)
            self._stop_btn.setEnabled(False)
            self._update_status("已停止")
            
            # 启用会话切换
            self._session_list.setEnabled(True)
            self._new_session_btn.setEnabled(True)
            self._delete_session_btn.setEnabled(True)

            self._save_current_session()
            self._update_export_button_state()
        except Exception as e:
            self._update_status(f"停止失败: {str(e)}")

    def _on_recognition_start(self, _: dict) -> None:
        self._chat_display.add_system_message("开始识别")
        self._current_sentence = ""

    def _on_sentence_begin(self, _: dict) -> None:
        self._current_sentence = ""
        self._chat_display.clear_temp_message()

    def _on_result_change(self, current_text: str, role_id: int) -> None:
        """处理中间结果：更新临时气泡"""
        print(f"UI接收中间结果：{current_text}（角色{role_id}）")
        if current_text.strip():
            self._chat_display.update_temp_message(current_text, role_id)

    def _on_sentence_end(self, full_sentence: str, role_id: int) -> None:
        """处理最终结果：完成临时气泡+添加新气泡"""
        print(f"UI接收最终结果：{full_sentence}（角色{role_id}）")
        if full_sentence.strip():
            self._chat_display.complete_temp_message(full_sentence)
            # self._chat_display.add_message(full_sentence, role_id) # 此处会造成重复显示，交由 _add_conversation_record 处理
        else:
            self._chat_display.clear_temp_message()

    def _on_recognition_complete(self, _: dict) -> None:
        self._chat_display.add_system_message("识别完成")
        self._stop_recognition() # 统一调用停止方法

    def _on_recognition_error(self, response: dict) -> None:
        error_msg = response.get('message', '未知错误')
        self._chat_display.add_system_message(f"识别失败: {error_msg}")
        self._chat_display.clear_temp_message()
        self._stop_recognition() # 统一调用停止方法

    def _update_status(self, message: str) -> None:
        """更新状态显示"""
        self._status_label.setText(message)
        print(f"状态: {message}")

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        """新增会话记录并更新UI"""
        role_name = "系统" if role_id == 0 else f"说话人{role_id}"
        self._conversation_records.append((timestamp, role_name, text))
        
        # 将最终确认的识别结果添加到UI
        if role_id != 0:
            self._chat_display.add_message(text, role_id)
        
        self._update_export_button_state()
        print(f"添加会话记录：{timestamp} | {role_name} | {text}")

    def _export_conversation(self) -> None:
        """导出会话记录为TXT文件"""
        if not self._conversation_records:
            self._chat_display.add_system_message("当前会话无记录可导出")
            return

        default_filename = f"{self._current_session_id}.txt"
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出会话记录",
            default_filename,
            "Text Files (*.txt);;All Files (*)"
        )

        if not file_path:
            return

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(f"=== 门诊医患对话记录 ({self._current_session_id}) ===\n")
                f.write(f"创建时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"记录条数：{len(self._conversation_records)}\n")
                f.write("=" * 50 + "\n\n")
                
                for idx, (timestamp, role_name, text) in enumerate(self._conversation_records, 1):
                    f.write(f"{idx:03d}. [{timestamp}] {role_name}：{text}\n")
                
                f.write("\n" + "=" * 50 + "\n")
                f.write("导出完成\n")

            success_msg = f"会话记录已导出至：\n{file_path}"
            self._chat_display.add_system_message(success_msg)
            print(success_msg)

        except Exception as e:
            error_msg = f"导出失败：{str(e)}"
            self._chat_display.add_system_message(error_msg)
            print(error_msg)

    def closeEvent(self, event) -> None:
        """窗口关闭事件，确保数据被保存"""
        self._stop_recognition()
        self._save_current_session()
        self._session_manager.save_sessions()
        event.accept()

# ==============================================================================
# 您原有的 main 函数，未做修改
# ==============================================================================
def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    window = SpeechRecognitionApp()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()