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
# --- ADDED --- 引入队列模块
import queue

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
    change_signal = pyqtSignal(str, int)
    end_signal = pyqtSignal(str, int)
    complete_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(dict)
    status_signal = pyqtSignal(str)
    new_message_signal = pyqtSignal(str, int, str)


class AsrListener(RtasrCallback):
    """讯飞ASR回调处理器，实现角色区分"""
    def __init__(self, signals: SignalEmitter) -> None:
        super().__init__()
        self._signals = signals
        self._cache: Dict[int, Tuple[str, int]] = {}
        self._current_idx: int = -1
        self._current_role: int = 1
        self._segment_ended: Dict[int, bool] = {}
        print("[AsrListener] Initialized.")

    def chunk(self, chunk: str, **kwargs) -> None:
        try:
            data = json.loads(chunk)
            if "code" in data and data["code"] != 0:
                error_msg = data.get("message", "未知错误")
                print(f"[AsrListener] Error from server: code={data['code']}, message={error_msg}")
                self._signals.error_signal.emit({"message": error_msg})
                self._signals.status_signal.emit(f"错误: {error_msg}")
                return
            if "ls" in data and data["ls"] is True:
                print("[AsrListener] Recognition session started (ls=True). Resetting states.")
                self._signals.start_signal.emit(data)
                self._signals.status_signal.emit("开始识别")
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()
                self._current_role = 1
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[AsrListener] Emitting new_message_signal for session start at {start_time}.")
                self._signals.new_message_signal.emit("=== 会话开始 ===", 0, start_time)
                return
            if "cn" in data and "st" in data["cn"]:
                cn_data = data["cn"]
                result_type = cn_data["st"]["type"]
                seg_id = data.get("seg_id", self._current_idx + 1)
                full_text = ""
                role_ids = []
                if seg_id not in self._segment_ended:
                    self._segment_ended[seg_id] = False
                if "rt" in cn_data["st"]:
                    for rt_item in cn_data["st"]["rt"]:
                        if "ws" in rt_item:
                            for ws_item in rt_item["ws"]:
                                if "cw" in ws_item:
                                    for cw_item in ws_item["cw"]:
                                        word = cw_item.get("w", "").strip()
                                        if word:
                                            full_text += word
                                        if "rl" in cw_item:
                                            role_ids.append(int(cw_item["rl"]))
                full_text = full_text.strip()
                if not full_text:
                    return
                current_role = self._current_role
                for rl in role_ids:
                    if rl != 0:
                        current_role = rl
                        if self._current_role != rl:
                            print(f"[AsrListener] Role changed from {self._current_role} to {rl}.")
                            self._current_role = rl
                        break
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                if result_type == "1":
                    print(f"[AsrListener] Emitting change_signal (intermediate): Role={current_role}, Text='{full_text}'")
                    self._signals.change_signal.emit(full_text, current_role)
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    print(f"[AsrListener] Emitting end_signal (final): Role={current_role}, Text='{full_text}'")
                    self._signals.end_signal.emit(full_text, current_role)
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id
                    self._segment_ended[seg_id] = True
                    print(f"[AsrListener] Emitting new_message_signal (final record): Role={current_role}, Time='{current_time}'")
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                elif result_type == "0" and self._segment_ended[seg_id]:
                    print(f"[AsrListener] Ignoring duplicate final result for seg_id {seg_id}: '{full_text}'")
                elif result_type == "2":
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


# ==============================================================================
# ===== Bug修复方案：新增 AudioStreamProxy 辅助类 =====
# ==============================================================================
class AudioStreamProxy:
    """
    一个代理流，用于解耦麦克风读取和SDK的音频消费。
    它表现得像一个流对象，但其数据源是一个队列。
    """
    def __init__(self, audio_queue: queue.Queue):
        self._queue = audio_queue

    def read(self, size: int) -> bytes:
        """
        SDK会调用这个方法来获取音频数据。
        它会阻塞，直到队列中有数据为止。
        """
        try:
            data = self._queue.get(block=True, timeout=1)
            if data is None:
                # 收到结束信号，返回空字节串以终止SDK的读取
                return b''
            return data
        except queue.Empty:
            # 超时，返回空字节串，让SDK继续循环，避免卡死
            return b''

    def close(self):
        # 这个方法可能会被SDK调用，我们在此不做任何事
        pass

# ==============================================================================
# ===== Bug修复方案：修改后的 AudioRecorder 类 =====
# ==============================================================================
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

        # --- ADDED --- 用于解耦的音频数据队列
        self._audio_queue = queue.Queue()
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
        listener: AsrListener
    ) -> Tuple[bool, str]:
        print("[AudioRecorder] Start method called.")
        try:
            self._client = client
            self._listener = listener
            self._is_recording = True
            self._last_send_time = time.time()
            
            # 清空上一轮可能残留的数据
            while not self._audio_queue.empty():
                self._audio_queue.get_nowait()
            print("[AudioRecorder] Audio queue cleared.")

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

            # --- MODIFIED --- 创建并使用代理流
            proxy = AudioStreamProxy(self._audio_queue)
            print("[AudioRecorder] Starting client stream with proxy object.")
            self._generator = client.stream(proxy) # 保持原有的API调用方式
            
            # 启动录音线程（生产者）
            print("[AudioRecorder] Starting record loop thread (Producer).")
            self._thread = threading.Thread(
                target=self._record_loop,
                daemon=True
            )
            self._thread.start()

            # 启动结果处理线程（消费者）
            print("[AudioRecorder] Starting result processing thread (Consumer).")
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
        """
        --- MODIFIED --- 
        音频录制循环，现在是生产者:
        1. 从真实麦克风读取数据
        2. 将数据放入队列
        3. 更新UI波形
        """
        print("[AudioRecorder] Record loop thread started.")
        try:
            while self._is_recording and self._stream and self._stream.is_active():
                # 1. 读取音频数据 (唯一的读取点)
                data = self._stream.read(
                    CHUNK_SIZE,
                    exception_on_overflow=False
                )

                # 2. 将数据放入队列，供代理流消费
                self._audio_queue.put(data)

                # 3. 更新波形数据
                audio_data = np.frombuffer(data, dtype=np.int16)
                normalized = audio_data.astype(np.float32) / 32768.0
                shift_size = len(normalized)
                self._waveform_data[:-shift_size] = self._waveform_data[shift_size:]
                self._waveform_data[-shift_size:] = normalized
                if self._data_callback:
                    self._data_callback(self._waveform_data.copy())
                
                # 更新时间戳（现在不再需要，但保留以防未来使用）
                self._last_send_time = time.time()
                
                # 这里不需要 sleep，因为 stream.read 本身就是阻塞的
                # time.sleep(AUDIO_SEND_INTERVAL)

            print("[AudioRecorder] Record loop finished.")
        except Exception as e:
            error_msg = f"录音错误: {e}"
            print(f"[AudioRecorder] ERROR in record loop: {error_msg}")
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"录音错误: {str(e)}"})

    def _process_results(self) -> None:
        """
        --- UNCHANGED ---
        此线程保持不变，依然负责从SDK的generator中获取结果。
        """
        print("[AudioRecorder] Result processing thread started.")
        if not self._generator or not self._listener:
            return
        try:
            for result in self._generator:
                if not self._is_recording:
                    break
                if result:
                    self._listener.chunk(result)
                time.sleep(0.001)
            print("[AudioRecorder] Result processing loop finished.")
        except Exception as e:
            error_msg = f"处理结果错误: {e}"
            print(f"[AudioRecorder] ERROR in result processing: {error_msg}")
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"处理结果错误: {str(e)}"})

    def stop(self) -> None:
        """停止录音和识别"""
        print("[AudioRecorder] Stop method called.")
        self._is_recording = False
        
        # --- ADDED --- 发送结束信号到队列，以 unblock 代理流的 read() 方法
        # 确保SDK可以优雅地结束
        self._audio_queue.put(None)

        if self._thread and self._thread.is_alive():
            print("[AudioRecorder] Waiting for record thread to join...")
            self._thread.join(timeout=1.0)
            print("[AudioRecorder] Record thread joined.")
            
        if hasattr(self, '_result_thread') and self._result_thread and self._result_thread.is_alive():
            print("[AudioRecorder] Waiting for result thread to join...")
            self._result_thread.join(timeout=1.0)
            print("[AudioRecorder] Result thread joined.")

        if self._stream:
            print("[AudioRecorder] Stopping and closing PyAudio stream.")
            if self._stream.is_active():
                self._stream.stop_stream()
            self._stream.close()

        if self._pyaudio:
            print("[AudioRecorder] Terminating PyAudio.")
            self._pyaudio.terminate()

        # 注意：此时不需要再手动调用 client.send({"end": True}) 或 client.close()
        # 因为当代理流返回 b'' 后，SDK内部会处理结束流程。

        print("[AudioRecorder] Recording stopped successfully.")

    def get_waveform_data(self) -> np.ndarray:
        return self._waveform_data.copy()

# ==============================================================================
# ===== 以下代码无需改动 =====
# ==============================================================================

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
        self.setFixedSize(100, 36)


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
        self._role_id = role_id
        self._is_temporary = is_temporary
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        if self._role_id == 1:
            layout.addStretch(1)
        bubble_text = f"（说话人{self._role_id}）{self._text}"
        bubble = QLabel(bubble_text)
        bubble.setWordWrap(True)
        bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bubble.setFont(QFont("微软雅黑", 11))
        font_metrics = QFontMetrics(bubble.font())
        text_width = font_metrics.width(bubble_text)
        bubble_padding = 48
        min_width = max(60, text_width + bubble_padding)
        max_width = 450
        if text_width + bubble_padding > max_width:
            bubble.setFixedWidth(max_width)
        else:
            bubble.setFixedWidth(min_width)
        if self._role_id == 1:
            if self._is_temporary:
                bubble.setStyleSheet("QLabel { background-color: #C7C7CC; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px; }")
            else:
                bubble.setStyleSheet("QLabel { background-color: #007AFF; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px; }")
        elif self._role_id >= 2:
            if self._is_temporary:
                bubble.setStyleSheet("QLabel { background-color: #C7CCCA; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px; }")
            else:
                bubble.setStyleSheet("QLabel { background-color: #34C759; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px; }")
        else:
            bubble.setStyleSheet("QLabel { background-color: #F2F2F7; color: #8E8E93; border-radius: 18px; padding: 10px 14px; margin: 2px; }")
        layout.addWidget(bubble)
        if self._role_id != 1:
            layout.addStretch(1)

    def update_text(self, text: str) -> None:
        self._text = text
        bubble = self.findChild(QLabel)
        if bubble:
            bubble_text = f"（说话人{self._role_id}）{text}"
            bubble.setText(bubble_text)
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
        if self._is_temporary:
            self._is_temporary = False
            bubble = self.findChild(QLabel)
            if bubble:
                if self._role_id == 1:
                    bubble.setStyleSheet("QLabel { background-color: #007AFF; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px; }")
                elif self._role_id >= 2:
                    bubble.setStyleSheet("QLabel { background-color: #34C759; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px; }")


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
        self.setStyleSheet("""
            QScrollArea { background-color: white; border: 1px solid #E5E5EA; border-radius: 10px; }
            QScrollBar:vertical { background-color: #F2F2F7; width: 8px; border-radius: 4px; }
            QScrollBar::handle:vertical { background-color: #C7C7CC; border-radius: 4px; min-height: 20px; }
            QScrollBar::handle:vertical:hover { background-color: #AEAEB2; }
        """)

    def add_message(self, text: str, role_id: int) -> None:
        if text.strip():
            print(f"[ChatDisplay] Adding final message for Role {role_id}: '{text.strip()}'")
            bubble = ChatBubble(text.strip(), role_id, is_temporary=False)
            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._auto_scroll()

    def update_temp_message(self, text: str, role_id: int) -> None:
        if not text.strip():
            return
        if self._current_temp_bubble is not None and self._current_role_id != role_id:
            print(f"[ChatDisplay] Role changed during temp message. Completing old bubble for Role {self._current_role_id}.")
            self.complete_temp_message(self._current_temp_bubble._text)
        if self._current_temp_bubble is None or self._current_role_id != role_id:
            print(f"[ChatDisplay] Creating new temp bubble for Role {role_id}.")
            self._current_role_id = role_id
            self._current_temp_bubble = ChatBubble(text.strip(), role_id, is_temporary=True)
            self._layout.insertWidget(self._layout.count() - 1, self._current_temp_bubble)
        else:
            self._current_temp_bubble.update_text(text.strip())
        self._auto_scroll()

    def complete_temp_message(self, final_text: str) -> None:
        if self._current_temp_bubble is not None:
            if final_text.strip():
                print(f"[ChatDisplay] Completing temp message with text: '{final_text}'")
                if final_text[-1] not in '。，,.;；？！':
                    final_text += '。'
                self._current_temp_bubble.update_text(final_text)
                self._current_temp_bubble.set_complete()
            else:
                print("[ChatDisplay] Removing empty temp bubble.")
                self._layout.removeWidget(self._current_temp_bubble)
                self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None
            self._auto_scroll()
    
    def clear(self) -> None:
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
        system_label.setStyleSheet("QLabel { color: #8E8E93; font-size: 12px; padding: 5px; background: transparent; }")
        self._layout.insertWidget(self._layout.count() - 1, system_label)
        self._auto_scroll()

    def _auto_scroll(self) -> None:
        QApplication.processEvents()
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class SpeechRecognitionApp(QWidget):
    """语音识别应用主窗口"""
    def __init__(self) -> None:
        super().__init__()
        print("[UI] Initializing SpeechRecognitionApp...")
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._signals = SignalEmitter()
        self._current_sentence = ""
        self._sessions: Dict[str, Dict] = {}
        self._current_session_id: Optional[str] = None
        self._conversation_records: List[Tuple[str, int, str]] = []
        print("[UI] Session management variables initialized.")
        self._init_ui()
        self._connect_signals()
        self._setup_client()
        self._setup_waveform()
        self._load_sessions()
        self._create_new_session(is_initial=True)
        print("[UI] App initialization complete.")

    def _init_ui(self) -> None:
        print("[UI] Initializing UI layout...")
        self.setWindowTitle("门诊医患对话数据采集（讯飞版）")
        self.setGeometry(200, 200, 1000, 700)
        self.setStyleSheet("QWidget { background-color: #FFFFFF; font-family: '微软雅黑', 'Segoe UI', Arial, sans-serif; }")
        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)
        left_panel = QWidget()
        left_panel.setFixedWidth(220)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(10)
        session_title = QLabel("会话列表")
        session_title.setStyleSheet("font-size: 16px; font-weight: 600; color: #1D1D1F; padding: 5px 0;")
        self._session_list_widget = QListWidget()
        self._session_list_widget.setStyleSheet("""
            QListWidget { border: 1px solid #E5E5EA; border-radius: 10px; font-size: 13px; }
            QListWidget::item { padding: 10px; }
            QListWidget::item:selected { background-color: #007AFF; color: white; border-radius: 5px; }
        """)
        session_btn_layout = QHBoxLayout()
        self._new_session_btn = QPushButton("新建会话")
        self._delete_session_btn = QPushButton("删除会话")
        session_btn_layout.addWidget(self._new_session_btn)
        session_btn_layout.addWidget(self._delete_session_btn)
        left_layout.addWidget(session_title)
        left_layout.addWidget(self._session_list_widget)
        left_layout.addLayout(session_btn_layout)
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(20)
        right_layout.setContentsMargins(0, 0, 0, 0)
        top_layout = QHBoxLayout()
        title = QLabel("门诊医患对话数据采集（带角色区分）")
        title.setAlignment(Qt.AlignLeft)
        title.setStyleSheet("QLabel { font-size: 20px; font-weight: 600; color: #1D1D1F; background: transparent; padding: 15px 0; }")
        top_layout.addWidget(title)
        top_layout.addStretch(1)
        self._export_btn = ExportButton("导出会话")
        self._export_btn.setEnabled(False)
        top_layout.addWidget(self._export_btn)
        right_layout.addLayout(top_layout)
        self._waveform_widget = pg.PlotWidget()
        self._setup_waveform_style()
        right_layout.addWidget(self._waveform_widget)
        self._chat_display = ChatDisplay()
        right_layout.addWidget(self._chat_display)
        self._status_label = QLabel("准备就绪")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("QLabel { color: #8E8E93; font-size: 12px; background: transparent; padding: 5px; }")
        right_layout.addWidget(self._status_label)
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
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)
        print("[UI] UI layout created successfully.")

    def _setup_waveform_style(self) -> None:
        self._waveform_widget.setBackground('#FFFFFF')
        self._waveform_widget.setYRange(-1, 1)
        self._waveform_widget.setFixedHeight(80)
        plot_item = self._waveform_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)
        self._waveform_widget.setMouseEnabled(x=False, y=False)
        self._waveform_widget.setStyleSheet("QWidget { border: 1px solid #E5E5EA; border-radius: 8px; background-color: #FFFFFF; }")
        print("[UI] Waveform plot style configured.")

    def _setup_waveform(self) -> None:
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._waveform_line = self._waveform_widget.plot(self._waveform_data, pen=pg.mkPen('#007AFF', width=1.5))
        self._recorder.set_waveform_callback(self._update_waveform)
        print("[UI] Waveform plot initialized and callback set.")

    def _update_waveform(self, data: np.ndarray) -> None:
        self._waveform_line.setData(data)

    def _connect_signals(self) -> None:
        print("[UI] Connecting signals to slots...")
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.begin_signal.connect(self._on_sentence_begin)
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
        print("[UI] All signals connected.")

    def _setup_client(self) -> None:
        print("[UI] Setting up RtasrClient...")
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
        print("[UI] Start button clicked.")
        if not self._client or not self._listener:
            msg = "识别器或监听器未初始化"
            print(f"[UI] ERROR: {msg}")
            self._update_status(msg)
            return
        try:
            print("[UI] Clearing current session records and chat display for new recording.")
            self._conversation_records.clear()
            self._chat_display.clear()
            success, message = self._recorder.start(self._client, self._listener)
            if success:
                print("[UI] Recorder started successfully. Updating UI state.")
                self._start_btn.setEnabled(False)
                self._stop_btn.setEnabled(True)
                self._export_btn.setEnabled(False)
                self._session_list_widget.setEnabled(False)
                self._update_status(message)
            else:
                print(f"[UI] Recorder failed to start: {message}")
                self._update_status(message)
        except Exception as e:
            error_msg = f"启动失败: {str(e)}"
            print(f"[UI] ERROR: {error_msg}")
            self._update_status(error_msg)

    def _stop_recognition(self, from_error: bool = False) -> None:
        if not from_error:
            print("[UI] Stop button clicked.")
        else:
            print("[UI] Stopping recognition due to an error.")
        try:
            self._recorder.stop()
            print("[UI] Updating UI state after stopping.")
            self._start_btn.setEnabled(True)
            self._stop_btn.setEnabled(False)
            self._session_list_widget.setEnabled(True)
            if not from_error:
                self._update_status("已停止")
            self._save_current_session()
            if len(self._conversation_records) > 0:
                print("[UI] Enabling export button as records exist.")
                self._export_btn.setEnabled(True)
        except Exception as e:
            error_msg = f"停止失败: {str(e)}"
            print(f"[UI] ERROR: {error_msg}")
            self._update_status(error_msg)

    def _on_recognition_start(self, _: dict) -> None:
        print("[UI] Handling start_signal.")
        self._chat_display.add_system_message("开始识别")
        self._current_sentence = ""

    def _on_sentence_begin(self, _: dict) -> None:
        print("[UI] Handling begin_signal.")
        self._current_sentence = ""
        self._chat_display.clear_temp_message()

    def _on_result_change(self, current_text: str, role_id: int) -> None:
        if current_text.strip():
            self._chat_display.update_temp_message(current_text, role_id)

    def _on_sentence_end(self, full_sentence: str, role_id: int) -> None:
        print(f"[UI] Handling end_signal: Role={role_id}, Text='{full_sentence}'")
        if full_sentence.strip():
            self._chat_display.complete_temp_message(full_sentence)
        else:
            self._chat_display.clear_temp_message()

    def _on_recognition_complete(self, _: dict) -> None:
        print("[UI] Handling complete_signal. Stopping recognition automatically.")
        self._chat_display.add_system_message("识别完成")
        self._stop_recognition()

    def _on_recognition_error(self, response: dict) -> None:
        error_msg = response.get('message', '未知错误')
        print(f"[UI] Handling error_signal: {error_msg}")
        self._chat_display.add_system_message(f"识别失败: {error_msg}")
        self._stop_recognition(from_error=True)
        self._chat_display.clear_temp_message()

    def _update_status(self, message: str) -> None:
        self._status_label.setText(message)
        print(f"[UI Status] {message}")

    def _load_sessions(self) -> None:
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
            self._sessions = {}
        self._populate_session_list()
        self._update_status(f"已加载 {len(self._sessions)} 个历史会话")

    def _save_sessions(self) -> None:
        print(f"[Session] Saving {len(self._sessions)} sessions to {SESSIONS_FILE}...")
        try:
            with open(SESSIONS_FILE, 'w', encoding='utf-8') as f:
                json.dump(self._sessions, f, ensure_ascii=False, indent=4)
            print("[Session] Sessions saved successfully.")
        except Exception as e:
            print(f"[Session] ERROR saving sessions: {e}")

    def _populate_session_list(self) -> None:
        print("[UI] Populating session list widget...")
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
        print(f"[UI] Session list populated with {len(sorted_sessions)} items.")

    def _create_new_session(self, is_initial: bool = False) -> None:
        if is_initial:
            print("[Session] Creating initial new session on startup.")
        else:
            print("[Session] 'New Session' button clicked. Creating new session.")
            self._save_current_session()
        session_id = f"session_{int(time.time())}"
        created_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[Session] New session created with ID: {session_id} at {created_at}")
        self._sessions[session_id] = {"created_at": created_at, "records": []}
        self._current_session_id = session_id
        self._conversation_records = self._sessions[session_id]["records"]
        self._populate_session_list()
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
        print("[UI] 'Delete Session' button clicked.")
        current_item = self._session_list_widget.currentItem()
        if not current_item:
            print("[UI] No session selected for deletion.")
            QMessageBox.warning(self, "提示", "请先选择一个要删除的会话。")
            return
        session_id_to_delete = current_item.data(Qt.UserRole)
        session_info = self._sessions[session_id_to_delete]['created_at']
        print(f"[Session] Requesting confirmation to delete session ID: {session_id_to_delete} ({session_info})")
        reply = QMessageBox.question(self, "确认删除", f"确定要删除会话 ({session_info}) 吗？\n此操作不可恢复。", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            print(f"[Session] User confirmed deletion. Deleting session {session_id_to_delete}.")
            del self._sessions[session_id_to_delete]
            self._save_sessions()
            self._populate_session_list()
            if session_id_to_delete == self._current_session_id:
                print("[Session] Deleted the active session. Creating a new one.")
                self._create_new_session()
            else:
                if self._session_list_widget.count() > 0:
                    print("[UI] Setting selection to the first item in the list after deletion.")
                    self._session_list_widget.setCurrentRow(0)
                else:
                    print("[Session] Session list is empty after deletion. Creating a new one.")
                    self._create_new_session()
        else:
            print("[Session] User cancelled deletion.")

    def _on_session_selection_changed(self, current_item: QListWidgetItem, previous_item: QListWidgetItem) -> None:
        if not current_item:
            return
        if previous_item:
            print("[Session] Selection changed. Saving previous session...")
            self._save_current_session()
        session_id = current_item.data(Qt.UserRole)
        if session_id == self._current_session_id:
            return
        print(f"[UI] Session selection changed to ID: {session_id}")
        self._current_session_id = session_id
        self._conversation_records = self._sessions.get(session_id, {}).get("records", [])
        print(f"[Session] Loaded {len(self._conversation_records)} records for the selected session.")
        self._display_session_records()
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._export_btn.setEnabled(len(self._conversation_records) > 0)
        self._update_status(f"查看历史会话: {self._sessions[session_id]['created_at']}")

    def _display_session_records(self) -> None:
        print("[UI] Displaying records for the current session.")
        self._chat_display.clear()
        if not self._conversation_records:
            print("[UI] No records to display for this session.")
            return
        for timestamp, role_id_or_name, text in self._conversation_records:
            role_id = 0
            if isinstance(role_id_or_name, int):
                role_id = role_id_or_name
            elif isinstance(role_id_or_name, str) and role_id_or_name.startswith("说话人"):
                try:
                    role_id = int(role_id_or_name.replace("说话人", ""))
                except ValueError:
                    role_id = 0
            if text.startswith("==="):
                 self._chat_display.add_system_message(f"[{timestamp}] {text}")
            else:
                self._chat_display.add_message(text, role_id)
        print(f"[UI] Finished displaying {len(self._conversation_records)} records.")
    
    def _save_current_session(self) -> None:
        if self._current_session_id and self._current_session_id in self._sessions:
            print(f"[Session] Saving {len(self._conversation_records)} records for session {self._current_session_id}.")
            self._save_sessions()

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        self._conversation_records.append((timestamp, role_id, text))
        print(f"[Session] Record added: {timestamp} | Role={role_id} | Text='{text}'")

    def _export_conversation(self) -> None:
        print("[UI] 'Export Session' button clicked.")
        if not self._conversation_records:
            msg = "当前会话无记录可导出"
            print(f"[UI] {msg}")
            self._chat_display.add_system_message(msg)
            return
        default_filename = f"医患对话记录_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        file_path, _ = QFileDialog.getSaveFileName(self, "导出会话记录", default_filename, "Text Files (*.txt);;All Files (*)")
        if not file_path:
            print("[UI] Export cancelled by user.")
            return
        print(f"[Export] Attempting to export conversation to: {file_path}")
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=== 门诊医患对话记录 ===\n")
                f.write(f"创建时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"记录条数：{len(self._conversation_records)}\n")
                f.write("=" * 50 + "\n\n")
                for idx, (timestamp, role_id, text) in enumerate(self._conversation_records, 1):
                    role_name = "系统" if role_id == 0 else f"说话人{role_id}"
                    f.write(f"{idx:03d}. [{timestamp}] {role_name}：{text}\n")
                f.write("\n" + "=" * 50 + "\n")
                f.write("导出完成\n")
            success_msg = f"会话记录已导出至：\n{file_path}"
            self._chat_display.add_system_message(success_msg)
            print(f"[Export] {success_msg}")
        except Exception as e:
            error_msg = f"导出失败：{str(e)}"
            self._chat_display.add_system_message(error_msg)
            print(f"[Export] ERROR: {error_msg}")

    def closeEvent(self, event) -> None:
        print("[UI] Close event triggered. Saving session and stopping recognition.")
        self._save_current_session()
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