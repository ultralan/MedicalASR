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
print("[ENV] .env file loaded.")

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

# --- 新增: 会话数据存储文件 ---
SESSIONS_FILE = "sessions.json"
print(f"[Config] Sessions will be stored in: {SESSIONS_FILE}")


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
        print(f"[AsrListener] Received chunk: {chunk[:150]}...") # 打印部分原始数据
        try:
            data = json.loads(chunk)
            
            # 1. 处理错误信息（服务端异常）
            if "code" in data and data["code"] != 0:
                error_msg = data.get("message", "未知错误")
                print(f"[AsrListener] ERROR received from server: code={data['code']}, message={error_msg}")
                self._signals.error_signal.emit({"message": error_msg})
                self._signals.status_signal.emit(f"错误: {error_msg}")
                return
            
            # 2. 处理识别开始状态（ls为true表示会话开始）
            if "ls" in data and data["ls"] is True:
                print("[AsrListener] Session START signal received. Resetting state.")
                self._signals.start_signal.emit(data)
                self._signals.status_signal.emit("开始识别")
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()  # 清空segment结束状态
                self._current_role = 1  # 重置角色
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._signals.new_message_signal.emit("=== 会话开始 ===", 0, start_time)
                return
            
            # 3. 处理中文识别结果
            if "cn" in data and "st" in data["cn"]:
                cn_data = data["cn"]
                result_type = cn_data["st"]["type"]  
                seg_id = data.get("seg_id", self._current_idx + 1)
                full_text = ""
                role_ids = []

                if seg_id not in self._segment_ended:
                    print(f"[AsrListener] New segment detected: seg_id={seg_id}")
                    self._segment_ended[seg_id] = False
                
                if "rt" in cn_data["st"]:
                    for rt_item in cn_data["st"]["rt"]:
                        if "ws" in rt_item:
                            for ws_item in rt_item["ws"]:
                                if "cw" in ws_item:
                                    for cw_item in ws_item["cw"]:
                                        word = cw_item.get("w", "").strip()
                                        if word: full_text += word
                                        if "rl" in cw_item: role_ids.append(int(cw_item["rl"]))
                
                full_text = full_text.strip()
                if not full_text:
                    print("[AsrListener] Ignoring empty text result.")
                    return
                
                current_role = self._current_role
                for rl in role_ids:
                    if rl != 0:
                        if current_role != rl: print(f"[AsrListener] Role CHANGE detected: from {self._current_role} to {rl}")
                        current_role = rl
                        self._current_role = rl
                        break
                
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                if result_type == "1":
                    print(f"[AsrListener] Emitting CHANGE signal: role={current_role}, text='{full_text}'")
                    self._signals.change_signal.emit(full_text, current_role)
                
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    print(f"[AsrListener] Emitting END signal (final result): seg_id={seg_id}, role={current_role}, text='{full_text}'")
                    self._signals.end_signal.emit(full_text, current_role)
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id
                    self._segment_ended[seg_id] = True
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                
                elif result_type == "0" and self._segment_ended[seg_id]:
                    print(f"[AsrListener] Ignoring DUPLICATE final result for seg_id={seg_id}.")
                
                elif result_type == "2":
                    print("[AsrListener] Session COMPLETE signal received.")
                    self._signals.complete_signal.emit(data)
                    self._signals.status_signal.emit("识别完成")
                    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self._signals.new_message_signal.emit("=== 会话结束 ===", 0, end_time)
                
                else:
                    print(f"[AsrListener] WARNING: Unknown result_type encountered: {result_type}")

        except json.JSONDecodeError as e:
            err_msg = f"JSON解析错误: {str(e)}, 原始数据: {chunk[:100]}"
            print(f"[AsrListener] CRITICAL: {err_msg}")
            self._signals.error_signal.emit({"message": err_msg})
        except Exception as e:
            err_msg = f"解析错误: {str(e)}"
            print(f"[AsrListener] CRITICAL: An unexpected error occurred in chunk processing: {err_msg}")
            self._signals.error_signal.emit({"message": err_msg})


class AudioRecorder:
    """音频录制器，负责采集麦克风输入并发送给ASR引擎"""
    def __init__(self) -> None:
        self._is_recording: bool = False
        self._pyaudio: Optional[pyaudio.PyAudio] = None
        self._stream: Optional[pyaudio.Stream] = None
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._thread: Optional[threading.Thread] = None
        self._waveform_data: np.ndarray = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._data_callback: Optional[Callable[[np.ndarray], None]] = None
        self._generator: Optional[Generator] = None
        self._last_send_time: float = 0.0
        print("[AudioRecorder] Initialized.")

    def set_waveform_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self._data_callback = callback
        print("[AudioRecorder] Waveform callback set.")

    def start(self, client: RtasrClient, listener: AsrListener) -> Tuple[bool, str]:
        print("[AudioRecorder] Starting...")
        try:
            self._client = client
            self._listener = listener
            self._is_recording = True
            self._last_send_time = time.time()

            self._pyaudio = pyaudio.PyAudio()
            self._stream = self._pyaudio.open(
                format=AUDIO_FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )
            print("[AudioRecorder] PyAudio stream opened.")

            self._generator = client.stream(self._stream)
            
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()
            print("[AudioRecorder] Record loop thread started.")

            self._result_thread = threading.Thread(target=self._process_results, daemon=True)
            self._result_thread.start()
            print("[AudioRecorder] Result processing thread started.")

            device_info = self._pyaudio.get_default_input_device_info()
            device_name = device_info.get('name', '未知设备')
            print(f"[AudioRecorder] Recording started successfully on device: {device_name}")
            return True, f"录音开始 - 设备: {device_name}"

        except Exception as e:
            print(f"[AudioRecorder] CRITICAL: Failed to start recording: {e}")
            return False, f"录音启动失败: {str(e)}"

    def _record_loop(self) -> None:
        print("[AudioRecorder] Record loop entered.")
        try:
            while self._is_recording and self._stream and self._stream.is_active():
                current_time = time.time()
                if current_time - self._last_send_time > UPLOAD_TIMEOUT:
                    error_msg = f"音频上传超时（超过{UPLOAD_TIMEOUT}秒）"
                    print(f"[AudioRecorder] TIMEOUT: {error_msg}")
                    if self._listener and hasattr(self._listener, '_signals'):
                        self._listener._signals.error_signal.emit({"message": error_msg})
                    self.stop()
                    return

                data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                audio_data = np.frombuffer(data, dtype=np.int16)
                normalized = audio_data.astype(np.float32) / 32768.0
                shift_size = len(normalized)
                self._waveform_data[:-shift_size] = self._waveform_data[shift_size:]
                self._waveform_data[-shift_size:] = normalized

                if self._data_callback: self._data_callback(self._waveform_data.copy())
                self._last_send_time = current_time
                time.sleep(AUDIO_SEND_INTERVAL)

        except Exception as e:
            print(f"[AudioRecorder] ERROR in record loop: {e}")
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"录音错误: {str(e)}"})
        print("[AudioRecorder] Record loop exited.")


    def _process_results(self) -> None:
        print("[AudioRecorder] Result processing loop entered.")
        if not self._generator or not self._listener:
            print("[AudioRecorder] ERROR: Generator or listener is not available for result processing.")
            return
        try:
            for result in self._generator:
                if not self._is_recording: break
                if result: self._listener.chunk(result)
                time.sleep(0.001)
        except Exception as e:
            print(f"[AudioRecorder] ERROR in result processing loop: {e}")
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"处理结果错误: {str(e)}"})
        print("[AudioRecorder] Result processing loop exited.")


    def stop(self) -> None:
        print("[AudioRecorder] Stopping...")
        if not self._is_recording:
            print("[AudioRecorder] Already stopped.")
            return
        self._is_recording = False

        try:
            if self._client and hasattr(self._client, 'send'):
                end_signal = json.dumps({"end": True}).encode('utf-8')
                self._client.send(end_signal)
                print("[AudioRecorder] 'end: True' signal sent to server.")
        except Exception as e:
            print(f"[AudioRecorder] ERROR sending 'end' signal: {e}")

        if self._thread and self._thread.is_alive():
            print("[AudioRecorder] Waiting for record thread to join...")
            self._thread.join(timeout=1.0)
            
        if hasattr(self, '_result_thread') and self._result_thread and self._result_thread.is_alive():
            print("[AudioRecorder] Waiting for result thread to join...")
            self._result_thread.join(timeout=1.0)

        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
            print("[AudioRecorder] PyAudio stream closed.")

        if self._pyaudio:
            self._pyaudio.terminate()
            print("[AudioRecorder] PyAudio instance terminated.")
        print("[AudioRecorder] Stop sequence completed.")


    def get_waveform_data(self) -> np.ndarray:
        return self._waveform_data.copy()

# ... (ModernButton and ExportButton classes remain the same) ...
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
# ... (ChatBubble class remains the same) ...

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
        self._current_role_id: int = 1
        self._setup_ui()
        print("[ChatDisplay] Initialized.")

    def _setup_ui(self) -> None:
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._container = QWidget()
        self._layout = QVBoxLayout(self._container)
        self._layout.setSpacing(5)
        self._layout.setContentsMargins(10, 10, 10, 10)
        self._layout.addStretch(1)
        self.setWidget(self._container)
        self.setStyleSheet(
            """
            QScrollArea {
                background-color: white;
                border: 1px solid #E5E5EA;
                border-radius: 10px;
            }
            /* ... (rest of the stylesheet) ... */
            """
        )

    def add_message(self, text: str, role_id: int) -> None:
        if text.strip():
            # print(f"[ChatDisplay] Adding final message: role={role_id}, text='{text.strip()}'")
            bubble = ChatBubble(text.strip(), role_id, is_temporary=False)
            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._auto_scroll()

    def update_temp_message(self, text: str, role_id: int) -> None:
        if not text.strip(): return

        if self._current_temp_bubble is not None and self._current_role_id != role_id:
            # print(f"[ChatDisplay] Role changed during temp message. Finalizing old bubble.")
            self.complete_temp_message(self._current_temp_bubble._text)  # type: ignore

        if self._current_temp_bubble is None or self._current_role_id != role_id:
            # print(f"[ChatDisplay] Creating new temp bubble: role={role_id}, text='{text.strip()}'")
            self._current_role_id = role_id
            self._current_temp_bubble = ChatBubble(text.strip(), role_id, is_temporary=True)
            self._layout.insertWidget(self._layout.count() - 1, self._current_temp_bubble)
        else:
            # print(f"[ChatDisplay] Updating existing temp bubble text.")
            self._current_temp_bubble.update_text(text.strip())
        self._auto_scroll()

    def complete_temp_message(self, final_text: str) -> None:
        if self._current_temp_bubble is not None:
            if final_text.strip():
                # print(f"[ChatDisplay] Finalizing temp message with text: '{final_text}'")
                if final_text[-1] not in '。，,.;；？！': final_text += '。'
                self._current_temp_bubble.update_text(final_text)
                self._current_temp_bubble.set_complete()
            else:
                # print("[ChatDisplay] Removing empty temp bubble.")
                self._layout.removeWidget(self._current_temp_bubble)
                self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None
            self._auto_scroll()
    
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
        if self._current_temp_bubble is not None:
            print("[ChatDisplay] Clearing temporary message bubble.")
            self._layout.removeWidget(self._current_temp_bubble)
            self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None

    def add_system_message(self, text: str) -> None:
        print(f"[ChatDisplay] Adding system message: '{text}'")
        system_label = QLabel(text)
        system_label.setAlignment(Qt.AlignCenter)
        system_label.setStyleSheet("/* ... */")
        self._layout.insertWidget(self._layout.count() - 1, system_label)
        self._auto_scroll()

    def _auto_scroll(self) -> None:
        QApplication.processEvents()
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class SpeechRecognitionApp(QWidget):
    """语音识别应用主窗口"""
    def __init__(self) -> None:
        print("\n" + "="*30 + "\n[App] Initializing SpeechRecognitionApp...\n" + "="*30)
        super().__init__()
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._signals = SignalEmitter()
        self._current_sentence = ""
        
        self._sessions: Dict[str, Dict] = {}
        self._current_session_id: Optional[str] = None
        self._conversation_records: List[Tuple[str, int, str]] = []

        self._init_ui()
        self._connect_signals()
        self._setup_client()
        self._setup_waveform()

        self._load_sessions()
        self._create_new_session(is_initial=True)
        print("[App] Initialization complete.")

    def _init_ui(self) -> None:
        print("[App] Initializing UI...")
        self.setWindowTitle("门诊医患对话数据采集（讯飞版）")
        self.setGeometry(200, 200, 1000, 700)
        self.setStyleSheet("/* ... */")

        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # Left Panel (Sessions)
        left_panel = QWidget()
        # ... (UI setup) ...
        self._session_list_widget = QListWidget()
        self._new_session_btn = QPushButton("新建会话")
        self._delete_session_btn = QPushButton("删除会话")
        
        # Right Panel (Main)
        right_panel = QWidget()
        # ... (UI setup) ...
        self._export_btn = ExportButton("导出会话")
        self._waveform_widget = pg.PlotWidget()
        self._chat_display = ChatDisplay()
        self._status_label = QLabel("准备就绪")
        self._start_btn = ModernButton("开始录音", primary=True)
        self._stop_btn = ModernButton("停止录音", primary=False)
        self._stop_btn.setEnabled(False)

        # (Layout code remains the same, omitted for brevity)
        left_layout = QVBoxLayout(left_panel)
        # ... add widgets to left_layout ...
        right_layout = QVBoxLayout(right_panel)
        # ... add widgets to right_layout ...
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)
        
        print("[App] UI Initialized.")

    def _setup_waveform_style(self) -> None:
        # (code remains the same)
        pass

    def _setup_waveform(self) -> None:
        print("[App] Setting up waveform plot...")
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._waveform_line = self._waveform_widget.plot(self._waveform_data, pen=pg.mkPen('#007AFF', width=1.5))
        self._recorder.set_waveform_callback(self._update_waveform)

    def _update_waveform(self, data: np.ndarray) -> None:
        self._waveform_line.setData(data)

    def _connect_signals(self) -> None:
        print("[App] Connecting signals to slots...")
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)

        self._start_btn.clicked.connect(self._start_recognition)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._export_btn.clicked.connect(self._export_conversation)
        
        self._new_session_btn.clicked.connect(self._create_new_session)
        self._delete_session_btn.clicked.connect(self._delete_selected_session)
        self._session_list_widget.currentItemChanged.connect(self._on_session_selection_changed)
        print("[App] Signals connected.")


    def _setup_client(self) -> None:
        print("[App] Setting up ASR client...")
        try:
            if not APP_ID or not API_KEY: raise ValueError("请配置APP_ID和API_KEY")
            self._listener = AsrListener(self._signals)
            self._client = RtasrClient(app_id=APP_ID, api_key=API_KEY, role_type=2, pd="medical", vad_mdn=1000, lang="cn")
            self._client.callback = self._listener
            self._update_status("初始化完成")
            print("[App] ASR client setup successful.")
        except Exception as e:
            self._update_status(f"初始化失败: {str(e)}")
            print(f"[App] CRITICAL: ASR client setup failed: {e}")

    def _start_recognition(self) -> None:
        print("\n[ACTION] Start Recognition button clicked.")
        if not self._client or not self._listener:
            self._update_status("识别器或监听器未初始化")
            print("[App] ERROR: Cannot start, client or listener not initialized.")
            return

        try:
            print(f"[App] Starting new recording for session: {self._current_session_id}")
            self._conversation_records.clear()
            self._chat_display.clear()
            
            success, message = self._recorder.start(self._client, self._listener)

            if success:
                self._start_btn.setEnabled(False)
                self._stop_btn.setEnabled(True)
                self._export_btn.setEnabled(False)
                self._session_list_widget.setEnabled(False)
                self._update_status(message)
                print("[App] Recognition started successfully.")
            else:
                self._update_status(message)
                print(f"[App] Recognition failed to start: {message}")

        except Exception as e:
            self._update_status(f"启动失败: {str(e)}")
            print(f"[App] CRITICAL: Exception during recognition start: {e}")

    def _stop_recognition(self, from_error: bool = False) -> None:
        print(f"\n[ACTION] Stop Recognition triggered. From error: {from_error}")
        try:
            self._recorder.stop()
            self._start_btn.setEnabled(True)
            self._stop_btn.setEnabled(False)
            self._session_list_widget.setEnabled(True)
            
            if not from_error: self._update_status("已停止")
            self._save_current_session()
            if len(self._conversation_records) > 0: self._export_btn.setEnabled(True)
            print("[App] Recognition stopped.")
        except Exception as e:
            self._update_status(f"停止失败: {str(e)}")
            print(f"[App] CRITICAL: Exception during recognition stop: {e}")


    def _on_recognition_start(self, _: dict) -> None:
        print("[EVENT] Recognition START received from listener.")
        self._chat_display.add_system_message("开始识别")
        self._current_sentence = ""

    def _on_result_change(self, current_text: str, role_id: int) -> None:
        # This is very frequent, so no log here to avoid clutter. The listener log is sufficient.
        if current_text.strip():
            self._chat_display.update_temp_message(current_text, role_id)

    def _on_sentence_end(self, full_sentence: str, role_id: int) -> None:
        print(f"[EVENT] Sentence END received: role={role_id}, text='{full_sentence}'")
        if full_sentence.strip():
            self._chat_display.complete_temp_message(full_sentence)
        else:
            self._chat_display.clear_temp_message()

    def _on_recognition_complete(self, _: dict) -> None:
        print("[EVENT] Recognition COMPLETE received from listener.")
        self._chat_display.add_system_message("识别完成")
        self._stop_recognition()

    def _on_recognition_error(self, response: dict) -> None:
        error_msg = response.get('message', '未知错误')
        print(f"[EVENT] Recognition ERROR received: {error_msg}")
        self._chat_display.add_system_message(f"识别失败: {error_msg}")
        self._stop_recognition(from_error=True)
        self._chat_display.clear_temp_message()

    def _update_status(self, message: str) -> None:
        self._status_label.setText(message)
        # print(f"[Status Update] {message}") # This can be noisy, disable for now.

    def _load_sessions(self) -> None:
        print(f"[Session] Loading sessions from '{SESSIONS_FILE}'...")
        try:
            if os.path.exists(SESSIONS_FILE):
                with open(SESSIONS_FILE, 'r', encoding='utf-8') as f:
                    self._sessions = json.load(f)
                print(f"[Session] Loaded {len(self._sessions)} sessions from file.")
            else:
                self._sessions = {}
                print(f"[Session] File not found. Initializing with empty session data.")
        except (json.JSONDecodeError, FileNotFoundError) as e:
            self._sessions = {}
            print(f"[Session] WARNING: Could not load sessions ({e}). Starting fresh.")
        self._populate_session_list()

    def _save_sessions(self) -> None:
        print(f"[Session] Saving {len(self._sessions)} sessions to '{SESSIONS_FILE}'...")
        try:
            with open(SESSIONS_FILE, 'w', encoding='utf-8') as f:
                json.dump(self._sessions, f, ensure_ascii=False, indent=4)
            print("[Session] Save complete.")
        except Exception as e:
            print(f"[Session] CRITICAL: Failed to save sessions: {e}")

    def _populate_session_list(self) -> None:
        print("[Session] Populating session list widget...")
        self._session_list_widget.blockSignals(True)
        self._session_list_widget.clear()
        
        sorted_sessions = sorted(self._sessions.items(), key=lambda item: item[1].get('created_at', ''), reverse=True)

        for session_id, session_data in sorted_sessions:
            created_at = session_data.get('created_at', '未知时间')
            item_text = datetime.datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S").strftime("%Y-%m-%d %H:%M")
            list_item = QListWidgetItem(f"会话: {item_text}")
            list_item.setData(Qt.UserRole, session_id)
            self._session_list_widget.addItem(list_item)
            
        self._session_list_widget.blockSignals(False)
        print(f"[Session] List populated with {len(sorted_sessions)} items.")


    def _create_new_session(self, is_initial: bool = False) -> None:
        print(f"\n[ACTION] Create New Session triggered. Is initial: {is_initial}")
        if not is_initial: self._save_current_session()

        session_id = f"session_{int(time.time())}"
        created_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self._sessions[session_id] = {"created_at": created_at, "records": []}
        self._current_session_id = session_id
        self._conversation_records = self._sessions[session_id]["records"]
        print(f"[Session] New session created: id={session_id}, created_at={created_at}")
        
        self._populate_session_list()
        for i in range(self._session_list_widget.count()):
            item = self._session_list_widget.item(i)
            if item.data(Qt.UserRole) == session_id:
                item.setSelected(True)
                self._session_list_widget.setCurrentItem(item)
                break
        
        self._chat_display.clear()
        self._chat_display.add_system_message(f"新会话已创建: {created_at}")
        self._update_status("准备开始新会话录音")
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._export_btn.setEnabled(False)

    def _delete_selected_session(self) -> None:
        print("\n[ACTION] Delete Session button clicked.")
        current_item = self._session_list_widget.currentItem()
        if not current_item:
            print("[Session] Delete aborted: No session selected.")
            QMessageBox.warning(self, "提示", "请先选择一个要删除的会话。")
            return

        session_id_to_delete = current_item.data(Qt.UserRole)
        session_info = self._sessions[session_id_to_delete]['created_at']
        print(f"[Session] Attempting to delete session: id={session_id_to_delete}, info='{session_info}'")

        reply = QMessageBox.question(self, "确认删除", f"确定要删除会话 ({session_info}) 吗？\n此操作不可恢复。", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

        if reply == QMessageBox.Yes:
            print("[Session] User confirmed deletion.")
            del self._sessions[session_id_to_delete]
            self._save_sessions()
            self._populate_session_list()

            if session_id_to_delete == self._current_session_id:
                print("[Session] Deleted the active session. Creating a new one.")
                self._create_new_session()
            else:
                if self._session_list_widget.count() > 0:
                    self._session_list_widget.setCurrentRow(0)
                else:
                    print("[Session] No sessions left after deletion. Creating a new one.")
                    self._create_new_session()
        else:
            print("[Session] User cancelled deletion.")


    def _on_session_selection_changed(self, current_item: QListWidgetItem, previous_item: QListWidgetItem) -> None:
        if not current_item: return # Avoids firing on clear()
        
        prev_id = previous_item.data(Qt.UserRole) if previous_item else "None"
        curr_id = current_item.data(Qt.UserRole)
        print(f"\n[UI] Session selection changed: from '{prev_id}' to '{curr_id}'")
        
        if previous_item: self._save_current_session()
        if curr_id == self._current_session_id:
            print("[Session] Selection is the same as current session, no change.")
            return

        self._current_session_id = curr_id
        self._conversation_records = self._sessions.get(curr_id, {}).get("records", [])
        print(f"[Session] Loaded {len(self._conversation_records)} records for session '{curr_id}'.")
        
        self._display_session_records()

        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._export_btn.setEnabled(len(self._conversation_records) > 0)
        self._update_status(f"查看历史会话: {self._sessions[curr_id]['created_at']}")

    def _display_session_records(self) -> None:
        print("[App] Displaying records for current session...")
        self._chat_display.clear()
        if not self._conversation_records:
            print("[App] No records to display.")
            return

        for timestamp, role_id_or_name, text in self._conversation_records:
            role_id = 0
            if isinstance(role_id_or_name, int): role_id = role_id_or_name
            elif isinstance(role_id_or_name, str) and role_id_or_name.startswith("说话人"):
                try: role_id = int(role_id_or_name.replace("说话人", ""))
                except ValueError: role_id = 0

            if text.startswith("==="): self._chat_display.add_system_message(f"[{timestamp}] {text}")
            else: self._chat_display.add_message(text, role_id)
        print(f"[App] Displayed {len(self._conversation_records)} records.")

    
    def _save_current_session(self) -> None:
        if self._current_session_id and self._current_session_id in self._sessions:
             print(f"[Session] Saving current session '{self._current_session_id}' with {len(self._conversation_records)} records.")
             self._save_sessions()
        else:
            print(f"[Session] Skipping save, no valid current session ID ({self._current_session_id}).")


    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        # print(f"[Record] Adding to memory: time={timestamp}, role={role_id}, text='{text}'")
        self._conversation_records.append((timestamp, role_id, text))

    def _export_conversation(self) -> None:
        print("\n[ACTION] Export Conversation button clicked.")
        if not self._conversation_records:
            print("[Export] No records to export.")
            self._chat_display.add_system_message("当前会话无记录可导出")
            return

        default_filename = f"医患对话记录_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        file_path, _ = QFileDialog.getSaveFileName(self, "导出会话记录", default_filename, "Text Files (*.txt);;All Files (*)")

        if not file_path:
            print("[Export] User cancelled file dialog.")
            return

        try:
            print(f"[Export] Writing {len(self._conversation_records)} records to '{file_path}'")
            with open(file_path, 'w', encoding='utf-8') as f:
                # (File writing logic remains the same)
                 for idx, (timestamp, role_id, text) in enumerate(self._conversation_records, 1):
                    role_name = "系统" if role_id == 0 else f"说话人{role_id}"
                    f.write(f"{idx:03d}. [{timestamp}] {role_name}：{text}\n")
            success_msg = f"会话记录已导出至：\n{file_path}"
            self._chat_display.add_system_message(success_msg)
            print("[Export] Export successful.")
        except Exception as e:
            error_msg = f"导出失败：{str(e)}"
            self._chat_display.add_system_message(error_msg)
            print(f"[Export] CRITICAL: Export failed: {e}")

    def closeEvent(self, event) -> None:
        print("\n[App] Close event triggered. Shutting down...")
        self._save_current_session()
        self._stop_recognition()
        event.accept()
        print("[App] Shutdown complete. Goodbye.")


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()