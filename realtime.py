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
# 【日志】导入traceback模块，用于打印完整的错误堆栈
import traceback

from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QFileDialog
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
CHUNK_SIZE = 1280
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
WAVEFORM_BUFFER_SIZE = 2048
AUDIO_SEND_INTERVAL = 0.04  # 40ms
UPLOAD_TIMEOUT = 15.0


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

    def chunk(self, chunk: str, **kwargs) -> None:
        # 【日志】打印从讯飞服务器收到的原始数据
        print(f"--- [RECV] 收到数据 <-- {chunk}")
        try:
            data = json.loads(chunk)
            
            if "code" in data and data["code"] != 0:
                error_msg = data.get("message", "未知错误")
                self._signals.error_signal.emit({"message": error_msg})
                self._signals.status_signal.emit(f"错误: {error_msg}")
                return
            
            if "ls" in data and data["ls"] is True:
                self._signals.start_signal.emit(data)
                self._signals.status_signal.emit("开始识别")
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()
                self._current_role = 1
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._signals.new_message_signal.emit("=== 会话开始 ===", 0, start_time)
                print("识别会话开始，重置所有状态")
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
                        self._current_role = rl
                        break
                
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                if result_type == "1":
                    self._signals.change_signal.emit(full_text, current_role)
                
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    self._signals.end_signal.emit(full_text, current_role)
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id
                    self._segment_ended[seg_id] = True
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                
                elif result_type == "0" and self._segment_ended[seg_id]:
                    pass # 忽略重复最终结果
                
                elif result_type == "2":
                    self._signals.complete_signal.emit(data)
                    self._signals.status_signal.emit("识别完成")
                    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self._signals.new_message_signal.emit("=== 会话结束 ===", 0, end_time)

        except Exception as e:
            # 【日志】增强错误捕获
            print(f"--- [ERROR] AsrListener.chunk 解析数据时出错 ---")
            traceback.print_exc()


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

    def set_waveform_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self._data_callback = callback

    # 【日志】重点监控此方法
    def start(self, client: RtasrClient, listener: AsrListener) -> Tuple[bool, str]:
        print("--- [DEBUG] 进入 AudioRecorder.start 方法 ---")
        try:
            self._client = client
            self._listener = listener
            self._is_recording = True
            self._last_send_time = time.time()

            # 【日志】第一处关键点：初始化PyAudio
            try:
                print("[DEBUG] 正在初始化 PyAudio...")
                self._pyaudio = pyaudio.PyAudio()
                print("[DEBUG] PyAudio 初始化成功。")
                print("[DEBUG] 正在打开麦克风音频流...")
                self._stream = self._pyaudio.open(
                    format=AUDIO_FORMAT, channels=CHANNELS, rate=SAMPLE_RATE,
                    input=True, frames_per_buffer=CHUNK_SIZE
                )
                print("[DEBUG] 麦克风音频流打开成功。")
            except Exception as e:
                print(f"--- [ERROR] 初始化PyAudio或打开麦克风失败！ ---")
                traceback.print_exc() # 打印详细的堆栈错误
                return False, f"音频设备错误: {e}"

            # 【日志】第二处关键点：与讯飞服务器建立连接
            try:
                print("[DEBUG] 正在调用 client.stream() 与讯飞服务器建立连接...")
                self._generator = client.stream(self._stream)
                print("[DEBUG] client.stream() 调用成功，连接已建立。")
            except Exception as e:
                print(f"--- [ERROR] 调用 client.stream() 建立连接时失败！这通常是网络或认证问题。 ---")
                traceback.print_exc()
                return False, f"连接讯飞服务器失败: {e}"

            # 【日志】第三处关键点：启动线程
            print("[DEBUG] 正在启动音频录制和结果处理线程...")
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()
            self._result_thread = threading.Thread(target=self._process_results, daemon=True)
            self._result_thread.start()
            print("[DEBUG] 所有线程已成功启动。")

            device_info = self._pyaudio.get_default_input_device_info()
            device_name = device_info.get('name', '未知设备')
            print(f"[DEBUG] AudioRecorder.start 方法成功结束。设备: {device_name}")
            return True, f"录音开始 - 设备: {device_name}"
        
        except Exception as e:
            print(f"--- [ERROR] AudioRecorder.start 方法发生未知顶级错误 ---")
            traceback.print_exc()
            return False, f"录音启动失败: {str(e)}"

    def _record_loop(self) -> None:
        try:
            while self._is_recording and self._stream and self._stream.is_active():
                current_time = time.time()
                if current_time - self._last_send_time > UPLOAD_TIMEOUT:
                    error_msg = f"音频上传超时（超过{UPLOAD_TIMEOUT}秒）"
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
            print(f"--- [ERROR] _record_loop 录音循环中出错 ---")
            traceback.print_exc()
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"录音错误: {str(e)}"})

    def _process_results(self) -> None:
        if not self._generator or not self._listener: return
        try:
            for result in self._generator:
                if not self._is_recording: break
                if result: self._listener.chunk(result)
                time.sleep(0.001)
        except Exception as e:
            print(f"--- [ERROR] _process_results 处理结果时出错 ---")
            traceback.print_exc()
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"处理结果错误: {str(e)}"})

    def stop(self) -> None:
        self._is_recording = False
        try:
            if self._client and hasattr(self._client, 'send'):
                end_signal = json.dumps({"end": True}).encode('utf-8')
                print(f"--- [SEND] 发送结束标志 --> {end_signal.decode()}")
                self._client.send(end_signal)
        except Exception as e:
            print(f"发送结束标识错误: {e}")
        if self._thread and self._thread.is_alive(): self._thread.join(timeout=1.0)
        if hasattr(self, '_result_thread') and self._result_thread and self._result_thread.is_alive():
            self._result_thread.join(timeout=1.0)
        if self._stream:
            try:
                if self._stream.is_active(): self._stream.stop_stream()
                self._stream.close()
            except Exception as e: print(f"关闭音频流错误: {e}")
        if self._pyaudio: self._pyaudio.terminate()
        self._stream = None; self._pyaudio = None; self._client = None; self._listener = None
        print("录音资源已停止并清理")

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
                    background-color: #007AFF; color: white; border: none;
                    border-radius: 22px; padding: 12px 24px; font-weight: 500;
                    font-size: 14px; min-width: 100px;
                }
                QPushButton:hover { background-color: #0056CC; }
                QPushButton:pressed { background-color: #004999; padding: 13px 25px 11px 23px; }
                QPushButton:disabled { background-color: #E5E5EA; color: #8E8E93; }
            """
        else:
            style = """
                QPushButton {
                    background-color: #8E8E93; color: white; border: none;
                    border-radius: 22px; padding: 12px 24px; font-weight: 500;
                    font-size: 14px; min-width: 100px;
                }
                QPushButton:hover { background-color: #6D6D70; }
                QPushButton:pressed { background-color: #48484A; padding: 13px 25px 11px 23px; }
                QPushButton:disabled { background-color: #E5E5EA; color: #8E8E93; }
            """
        self.setStyleSheet(style)


class ExportButton(ModernButton):
    """导出按钮自定义样式"""
    def __init__(self, text: str = "导出会话") -> None:
        super().__init__(text, primary=False)
        self._setup_export_style()

    def _setup_export_style(self) -> None:
        self.setStyleSheet("""
            QPushButton {
                background-color: #34C759; color: white; border: none;
                border-radius: 18px; padding: 8px 16px; font-weight: 500;
                font-size: 12px; min-width: 80px;
            }
            QPushButton:hover { background-color: #28A745; }
            QPushButton:pressed { background-color: #1F8834; padding: 9px 17px 7px 15px; }
            QPushButton:disabled { background-color: #E5E5EA; color: #8E8E93; }
        """)
        self.setFixedSize(100, 36)


class ChatBubble(QFrame):
    """聊天气泡组件"""
    def __init__(self, text: str, role_id: int, is_temporary: bool = False) -> None:
        super().__init__()
        self._text = text; self._role_id = role_id; self._is_temporary = is_temporary
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self); layout.setContentsMargins(10, 5, 10, 5)
        if self._role_id == 1: layout.addStretch(1)
        bubble_text = f"（说话人{self._role_id}）{self._text}"; bubble = QLabel(bubble_text)
        bubble.setWordWrap(True); bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bubble.setFont(QFont("微软雅黑", 11)); font_metrics = QFontMetrics(bubble.font())
        text_width = font_metrics.width(bubble_text); bubble_padding = 48
        min_width = max(60, text_width + bubble_padding); max_width = 450
        if text_width + bubble_padding > max_width: bubble.setFixedWidth(max_width)
        else: bubble.setFixedWidth(min_width)
        if self._role_id == 1:
            style = "background-color: {}; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;"
            bubble.setStyleSheet(style.format("#C7C7CC" if self._is_temporary else "#007AFF"))
        elif self._role_id >= 2:
            style = "background-color: {}; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;"
            bubble.setStyleSheet(style.format("#C7CCCA" if self._is_temporary else "#34C759"))
        else:
            bubble.setStyleSheet("background-color: #F2F2F7; color: #8E8E93; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        layout.addWidget(bubble)
        if self._role_id != 1: layout.addStretch(1)

    def update_text(self, text: str) -> None:
        self._text = text; bubble = self.findChild(QLabel)
        if bubble:
            bubble_text = f"（说话人{self._role_id}）{text}"; bubble.setText(bubble_text)
            font_metrics = QFontMetrics(bubble.font()); text_width = font_metrics.width(bubble_text)
            bubble_padding = 48; min_width = max(60, text_width + bubble_padding); max_width = 450
            if text_width + bubble_padding > max_width:
                bubble.setWordWrap(True); bubble.setFixedWidth(max_width)
            else:
                bubble.setWordWrap(False); bubble.setFixedWidth(min_width)

    def set_complete(self) -> None:
        if self._is_temporary:
            self._is_temporary = False; bubble = self.findChild(QLabel)
            if bubble:
                if self._role_id == 1:
                    bubble.setStyleSheet("background-color: #007AFF; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
                elif self._role_id >= 2:
                    bubble.setStyleSheet("background-color: #34C759; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")


class ChatDisplay(QScrollArea):
    """聊天显示区域"""
    def __init__(self) -> None:
        super().__init__()
        self._current_temp_bubble: Optional[ChatBubble] = None
        self._current_role_id: int = 1
        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWidgetResizable(True); self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._container = QWidget(); self._layout = QVBoxLayout(self._container)
        self._layout.setSpacing(5); self._layout.setContentsMargins(10, 10, 10, 10)
        self._layout.addStretch(1); self.setWidget(self._container)
        self.setStyleSheet("""
            QScrollArea { background-color: white; border: 1px solid #E5E5EA; border-radius: 10px; }
            QScrollBar:vertical { background-color: #F2F2F7; width: 8px; border-radius: 4px; }
            QScrollBar::handle:vertical { background-color: #C7C7CC; border-radius: 4px; min-height: 20px; }
            QScrollBar::handle:vertical:hover { background-color: #AEAEB2; }
        """)

    def clear(self) -> None:
        if self._current_temp_bubble:
            self._current_temp_bubble.deleteLater(); self._current_temp_bubble = None
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()

    def add_message(self, text: str, role_id: int) -> None:
        if text.strip():
            bubble = ChatBubble(text.strip(), role_id, is_temporary=False)
            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._auto_scroll()

    def update_temp_message(self, text: str, role_id: int) -> None:
        if not text.strip(): return
        if self._current_temp_bubble is not None and self._current_role_id != role_id:
            self.complete_temp_message(self._current_temp_bubble._text)
        if self._current_temp_bubble is None or self._current_role_id != role_id:
            self._current_role_id = role_id
            self._current_temp_bubble = ChatBubble(text.strip(), role_id, is_temporary=True)
            self._layout.insertWidget(self._layout.count() - 1, self._current_temp_bubble)
        else:
            self._current_temp_bubble.update_text(text.strip())
        self._auto_scroll()

    def complete_temp_message(self, final_text: str) -> None:
        if self._current_temp_bubble is not None:
            if final_text.strip():
                if final_text[-1] not in '。，,.;；？！': final_text += '。'
                self._current_temp_bubble.update_text(final_text)
                self._current_temp_bubble.set_complete()
            else:
                self._layout.removeWidget(self._current_temp_bubble); self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None
            self._auto_scroll()

    def clear_temp_message(self) -> None:
        if self._current_temp_bubble is not None:
            self._layout.removeWidget(self._current_temp_bubble)
            self._current_temp_bubble.deleteLater(); self._current_temp_bubble = None

    def add_system_message(self, text: str) -> None:
        system_label = QLabel(text); system_label.setAlignment(Qt.AlignCenter)
        system_label.setStyleSheet("QLabel { color: #8E8E93; font-size: 12px; padding: 5px; background: transparent; }")
        self._layout.insertWidget(self._layout.count() - 1, system_label); self._auto_scroll()

    def _auto_scroll(self) -> None:
        QApplication.processEvents()
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class SpeechRecognitionApp(QWidget):
    """语音识别应用主窗口"""
    def __init__(self) -> None:
        super().__init__()
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._signals = SignalEmitter()
        self._conversation_records: List[Tuple[str, int, str]] = []
        self._init_ui()
        self._connect_signals()
        self._setup_waveform()

    def _init_ui(self) -> None:
        self.setWindowTitle("门诊医患对话数据采集（讯飞版）"); self.setGeometry(200, 200, 800, 700)
        self.setStyleSheet("QWidget { background-color: #FFFFFF; font-family: '微软雅黑', 'Segoe UI', Arial, sans-serif; }")
        main_layout = QVBoxLayout(self); main_layout.setSpacing(20); main_layout.setContentsMargins(20, 20, 20, 20)
        top_layout = QHBoxLayout()
        title = QLabel("门诊医患对话数据采集（带角色区分）"); title.setAlignment(Qt.AlignLeft)
        title.setStyleSheet("QLabel { font-size: 20px; font-weight: 600; color: #1D1D1F; background: transparent; padding: 15px 0; }")
        top_layout.addWidget(title); top_layout.addStretch(1)
        self._export_btn = ExportButton("导出会话"); self._export_btn.clicked.connect(self._export_conversation)
        self._export_btn.setEnabled(False); top_layout.addWidget(self._export_btn)
        main_layout.addLayout(top_layout)
        self._waveform_widget = pg.PlotWidget(); self._setup_waveform_style(); main_layout.addWidget(self._waveform_widget)
        self._chat_display = ChatDisplay(); main_layout.addWidget(self._chat_display)
        self._status_label = QLabel("准备就绪"); self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("QLabel { color: #8E8E93; font-size: 12px; background: transparent; padding: 5px; }")
        main_layout.addWidget(self._status_label)
        btn_layout = QHBoxLayout(); btn_layout.addStretch(1)
        self._start_btn = ModernButton("开始录音", primary=True); self._start_btn.clicked.connect(self._start_recognition)
        btn_layout.addWidget(self._start_btn); btn_layout.addSpacing(15)
        self._stop_btn = ModernButton("停止录音", primary=False); self._stop_btn.clicked.connect(self._stop_recognition)
        self._stop_btn.setEnabled(False); btn_layout.addWidget(self._stop_btn)
        btn_layout.addStretch(1); main_layout.addLayout(btn_layout)

    def _setup_waveform_style(self) -> None:
        self._waveform_widget.setBackground('#FFFFFF'); self._waveform_widget.setYRange(-1, 1)
        self._waveform_widget.setFixedHeight(80); plot_item = self._waveform_widget.getPlotItem()
        plot_item.hideAxis('left'); plot_item.hideAxis('bottom'); plot_item.hideButtons(); plot_item.setMenuEnabled(False)
        self._waveform_widget.setMouseEnabled(x=False, y=False)
        self._waveform_widget.setStyleSheet("QWidget { border: 1px solid #E5E5EA; border-radius: 8px; background-color: #FFFFFF; }")

    def _setup_waveform(self) -> None:
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._waveform_line = self._waveform_widget.plot(self._waveform_data, pen=pg.mkPen('#007AFF', width=1.5))
        self._recorder.set_waveform_callback(self._update_waveform)

    def _update_waveform(self, data: np.ndarray) -> None: self._waveform_line.setData(data)

    def _connect_signals(self) -> None:
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.begin_signal.connect(self._on_sentence_begin)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)

    def _initialize_session(self) -> bool:
        """为新会话初始化讯飞RTASR客户端和监听器（使用您原来的参数）"""
        print("\n--- [DEBUG] 进入 _initialize_session 方法 ---")
        try:
            print(f"[DEBUG] 检查环境变量 APP_ID 和 API_KEY...")
            safe_app_id = f"{APP_ID[:4]}...{APP_ID[-4:]}" if APP_ID and len(APP_ID) > 8 else "未设置或过短"
            safe_api_key = f"{API_KEY[:4]}...{API_KEY[-4:]}" if API_KEY and len(API_KEY) > 8 else "未设置或过短"
            print(f"[DEBUG] APP_ID: {safe_app_id}")
            print(f"[DEBUG] API_KEY: {safe_api_key}")
            if not APP_ID or not API_KEY:
                raise ValueError("环境变量 APP_ID 或 API_KEY 未加载，请检查 .env 文件是否存在且配置正确。")
            self._listener = AsrListener(self._signals)
            rtasr_params = { "app_id": APP_ID, "api_key": "YOUR_API_KEY", "role_type": 2, "pd": "medical", "vad_mdn": 1000, "lang": "cn" }
            print(f"[DEBUG] 准备使用以下参数初始化 RtasrClient: \n{json.dumps(rtasr_params, indent=4)}")
            print("[DEBUG] 正在初始化 RtasrClient...")
            self._client = RtasrClient(app_id=APP_ID, api_key=API_KEY, role_type=2, pd="medical", vad_mdn=1000, lang="cn")
            self._client.callback = self._listener
            print("[DEBUG] RtasrClient 初始化成功。")
            self._update_status("初始化成功，准备开始")
            print("--- [DEBUG] _initialize_session 方法成功结束 ---")
            return True
        except Exception as e:
            print(f"--- [ERROR] _initialize_session 方法执行失败！ ---")
            print("错误类型:", type(e).__name__); print("错误信息:", e)
            print("--- 详细错误堆栈 ---"); traceback.print_exc(); print("--------------------")
            self._update_status(f"初始化失败: {str(e)}")
            self._client = None; self._listener = None
            return False

    def _start_recognition(self) -> None:
        """开始识别：创建新会话并启动录音"""
        print("\n================== [EVENT] 点击了“开始录音” ==================")
        print("--- [DEBUG] 进入 _start_recognition 方法 ---")
        if not self._initialize_session():
            print("--- [DEBUG] _initialize_session 返回失败，启动流程中止。 ---")
            return
        try:
            self._chat_display.clear(); self._conversation_records.clear(); self._export_btn.setEnabled(False)
            if not self._client or not self._listener: raise RuntimeError("客户端或监听器未能成功初始化")
            print("[DEBUG] 初始化成功，准备调用 self._recorder.start...")
            success, message = self._recorder.start(self._client, self._listener)
            print(f"[DEBUG] self._recorder.start 返回: success={success}, message='{message}'")
            if success:
                self._start_btn.setEnabled(False); self._stop_btn.setEnabled(True)
                self._update_status(message); print("[DEBUG] UI状态更新：开始按钮禁用，停止按钮启用。")
            else:
                self._update_status(message); self._start_btn.setEnabled(True)
                self._stop_btn.setEnabled(False); print("[DEBUG] 启动失败，UI状态重置。")
        except Exception as e:
            print(f"--- [ERROR] _start_recognition 方法在调用 recorder 后发生未知错误 ---"); traceback.print_exc()
            self._update_status(f"启动失败: {str(e)}")

    def _stop_recognition(self) -> None:
        try:
            self._recorder.stop(); self._start_btn.setEnabled(True); self._stop_btn.setEnabled(False)
            self._update_status("已停止"); self._client = None; self._listener = None
            if len(self._conversation_records) > 2: self._export_btn.setEnabled(True)
        except Exception as e: self._update_status(f"停止失败: {str(e)}")

    def _on_recognition_start(self, _: dict) -> None: self._chat_display.add_system_message("开始识别")
    def _on_sentence_begin(self, _: dict) -> None: self._chat_display.clear_temp_message()
    def _on_result_change(self, current_text: str, role_id: int) -> None:
        if current_text.strip(): self._chat_display.update_temp_message(current_text, role_id)

    def _on_sentence_end(self, full_sentence: str, role_id: int) -> None:
        if full_sentence.strip(): self._chat_display.complete_temp_message(full_sentence)
        else: self._chat_display.clear_temp_message()

    def _on_recognition_complete(self, _: dict) -> None:
        self._chat_display.add_system_message("识别完成"); self._stop_recognition()

    def _on_recognition_error(self, response: dict) -> None:
        error_msg = response.get('message', '未知错误')
        self._chat_display.add_system_message(f"识别失败: {error_msg}")
        self._stop_recognition(); self._chat_display.clear_temp_message()

    def _update_status(self, message: str) -> None:
        self._status_label.setText(message); print(f"状态: {message}")

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        role_name = "系统" if role_id == 0 else f"说话人{role_id}"
        self._conversation_records.append((timestamp, role_name, text))

    def _export_conversation(self) -> None:
        if not self._conversation_records:
            self._chat_display.add_system_message("无会话记录可导出"); return
        default_filename = f"医患对话记录_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        file_path, _ = QFileDialog.getSaveFileName(self, "导出会话记录", default_filename, "Text Files (*.txt);;All Files (*)")
        if not file_path: return
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=== 门诊医患对话记录 ===\n")
                f.write(f"创建时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"记录条数：{len(self._conversation_records)}\n")
                f.write("=" * 50 + "\n\n")
                for idx, (timestamp, role_name, text) in enumerate(self._conversation_records, 1):
                    f.write(f"{idx:03d}. [{timestamp}] {role_name}：{text}\n")
                f.write("\n" + "=" * 50 + "\n"); f.write("导出完成\n")
            self._chat_display.add_system_message(f"会话记录已导出至：\n{file_path}")
        except Exception as e:
            self._chat_display.add_system_message(f"导出失败：{str(e)}")

    def closeEvent(self, event) -> None:
        self._stop_recognition(); event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()