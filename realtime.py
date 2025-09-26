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
import traceback
import os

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
    QSplitter,
    QMessageBox,
    QListWidgetItem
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
from dotenv import load_dotenv
import hmac
import base64
import hashlib

# 加载环境变量
load_dotenv()

# --- 全局配置 ---
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')
SESSIONS_DIR = "sessions"  # 会话保存目录

# 音频参数
CHUNK_SIZE = 1280
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
WAVEFORM_BUFFER_SIZE = 2048
AUDIO_SEND_INTERVAL = 0.04
UPLOAD_TIMEOUT = 15.0


# 会话文件管理器
class SessionManager:
    """负责所有会话文件的读写操作"""
    def __init__(self, directory: str):
        self.directory = directory
        if not os.path.exists(self.directory):
            os.makedirs(self.directory)
            print(f"创建会话目录: {self.directory}")

    def get_session_path(self, session_id: str) -> str:
        """根据会话ID获取完整文件路径"""
        return os.path.join(self.directory, f"{session_id}.json")

    def list_sessions(self) -> List[Dict]:
        """扫描目录，返回所有会话的摘要列表"""
        sessions = []
        for filename in sorted(os.listdir(self.directory), reverse=True):
            if filename.endswith(".json"):
                session_id = filename[:-5]
                session_path = self.get_session_path(session_id)
                try:
                    with open(session_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        sessions.append({
                            "session_id": data.get("session_id", session_id),
                            "created_at": data.get("created_at", "未知时间")
                        })
                except Exception as e:
                    print(f"加载会话失败 {filename}: {e}")
        return sessions

    def create_session(self) -> Dict:
        """创建一个新的空会话文件"""
        now = datetime.datetime.now()
        session_id = now.strftime("session_%Y%m%d_%H%M%S")
        created_at = now.strftime("%Y-%m-%d %H:%M:%S")
        
        session_data = {
            "session_id": session_id,
            "created_at": created_at,
            "records": []
        }
        
        session_path = self.get_session_path(session_id)
        with open(session_path, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, ensure_ascii=False, indent=4)
        
        print(f"创建新会话: {session_id}")
        return session_data

    def load_session(self, session_id: str) -> Optional[Dict]:
        """加载指定会话的完整内容"""
        session_path = self.get_session_path(session_id)
        if not os.path.exists(session_path):
            return None
        try:
            with open(session_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"加载会话 {session_id} 失败: {e}")
            return None

    def delete_session(self, session_id: str) -> None:
        """删除一个会话文件"""
        session_path = self.get_session_path(session_id)
        if os.path.exists(session_path):
            os.remove(session_path)
            print(f"删除会话: {session_id}")

    def add_record_to_session(self, session_id: str, record: Dict) -> None:
        """向指定会话追加一条记录并保存"""
        session_data = self.load_session(session_id)
        if session_data:
            session_data["records"].append(record)
            session_path = self.get_session_path(session_id)
            try:
                with open(session_path, 'w', encoding='utf-8') as f:
                    json.dump(session_data, f, ensure_ascii=False, indent=4)
            except Exception as e:
                print(f"追加记录到 {session_id} 失败: {e}")


# --- SignalEmitter, AsrListener, AudioRecorder 等类 ---
class SignalEmitter(QObject):
    start_signal = pyqtSignal(dict)
    begin_signal = pyqtSignal(dict)
    change_signal = pyqtSignal(str, int)
    end_signal = pyqtSignal(str, int)
    complete_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(dict)
    status_signal = pyqtSignal(str)
    new_message_signal = pyqtSignal(str, int, str)

class AsrListener(RtasrCallback):
    def __init__(self, signals: SignalEmitter) -> None:
        super().__init__()
        self._signals = signals
        self._cache: Dict[int, Tuple[str, int]] = {}
        self._current_idx: int = -1
        self._current_role: int = 1
        self._segment_ended: Dict[int, bool] = {}
        
    def chunk(self, chunk: str, **kwargs) -> None:
        try:
            data = json.loads(chunk)
            if "code" in data and data["code"] != 0:
                self._signals.error_signal.emit(data)
                return
            if "ls" in data and data["ls"] is True:
                self._signals.start_signal.emit(data)
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()
                self._current_role = 1
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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
                elif result_type == "2":
                    self._signals.complete_signal.emit(data)
                    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self._signals.new_message_signal.emit("=== 会话结束 ===", 0, end_time)
        except Exception:
            traceback.print_exc()

class AudioRecorder:
    def __init__(self) -> None:
        self._is_recording: bool = False
        self._pyaudio: Optional[pyaudio.PyAudio] = None
        self._stream: Optional[pyaudio.Stream] = None
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._thread: Optional[threading.Thread] = None
        self._result_thread: Optional[threading.Thread] = None  # 明确定义
        self._waveform_data: np.ndarray = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._data_callback: Optional[Callable[[np.ndarray], None]] = None
        self._generator: Optional[Generator] = None
        self._last_send_time: float = 0.0
        self._stop_event = threading.Event()  # 添加停止事件
        
    def set_waveform_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self._data_callback = callback
        
    def start(self, client: RtasrClient, listener: AsrListener) -> Tuple[bool, str]:
        try:
            self._client = client
            self._listener = listener
            self._is_recording = True
            self._stop_event.clear()  # 清除停止事件
            self._last_send_time = time.time()
            self._pyaudio = pyaudio.PyAudio()
            self._stream = self._pyaudio.open(
                format=AUDIO_FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )
            self._generator = client.stream(self._stream)
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()
            self._result_thread = threading.Thread(target=self._process_results, daemon=True)
            self._result_thread.start()
            device_info = self._pyaudio.get_default_input_device_info()
            device_name = device_info.get('name', '未知设备')
            return True, f"录音开始 - 设备: {device_name}"
        except Exception as e:
            traceback.print_exc()
            self._cleanup_resources()  # 出错时清理资源
            return False, f"录音启动失败: {e}"
            
    def _record_loop(self) -> None:
        try:
            while self._is_recording and not self._stop_event.is_set():
                try:
                    if self._stream and self._stream.is_active():
                        data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                        audio_data = np.frombuffer(data, dtype=np.int16)
                        normalized = audio_data.astype(np.float32) / 32768.0
                        shift_size = len(normalized)
                        self._waveform_data[:-shift_size] = self._waveform_data[shift_size:]
                        self._waveform_data[-shift_size:] = normalized
                        if self._data_callback:
                            self._data_callback(self._waveform_data.copy())
                        time.sleep(AUDIO_SEND_INTERVAL)
                    else:
                        break
                except Exception as e:
                    print(f"录音循环错误: {e}")
                    break
        except Exception:
            traceback.print_exc()
            
    def _process_results(self) -> None:
        if not self._generator or not self._listener:
            return
        try:
            for result in self._generator:
                if not self._is_recording or self._stop_event.is_set():
                    break
                if result:
                    self._listener.chunk(result)
        except Exception as e:
            print(f"处理结果错误: {e}")
            traceback.print_exc()
            
    def stop(self) -> None:
        """安全地停止录音"""
        print("开始停止录音...")
        self._is_recording = False
        self._stop_event.set()  # 设置停止事件
        
        # 发送结束信号给ASR服务
        try:
            if self._client and hasattr(self._client, 'send'):
                end_signal = json.dumps({"end": True}).encode('utf-8')
                self._client.send(end_signal)
        except Exception as e:
            print(f"发送结束信号失败: {e}")
        
        # 等待线程结束（增加超时时间）
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            
        if self._result_thread and self._result_thread.is_alive():
            self._result_thread.join(timeout=2.0)
        
        # 清理资源
        self._cleanup_resources()
        print("录音已停止")
        
    def _cleanup_resources(self) -> None:
        """清理所有资源"""
        # 关闭音频流
        if self._stream:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception as e:
                print(f"关闭音频流失败: {e}")
            finally:
                self._stream = None
        
        # 终止PyAudio（只在确实需要时）
        if self._pyaudio:
            try:
                self._pyaudio.terminate()
            except Exception as e:
                print(f"终止PyAudio失败: {e}")
            finally:
                self._pyaudio = None
        
        # 清理其他引用
        self._client = None
        self._listener = None
        self._generator = None

# --- UI 组件类 ---
class ModernButton(QPushButton):
    def __init__(self, text: str, primary: bool = True, icon: Optional[QIcon] = None) -> None:
        super().__init__(text)
        if icon:
            self.setIcon(icon)
            self.setIconSize(QSize(16, 16))
        style_base = "border: none; border-radius: {0}px; padding: {1}px {2}px; font-weight: 500; font-size: 14px; min-width: {3}px;"
        if primary:
            self.setStyleSheet(f"QPushButton {{ background-color: #007AFF; color: white; {style_base.format(22, 12, 24, 100)} }} QPushButton:hover {{ background-color: #0056CC; }} QPushButton:pressed {{ background-color: #004999; }} QPushButton:disabled {{ background-color: #E5E5EA; color: #8E8E93; }}")
        else:
            self.setStyleSheet(f"QPushButton {{ background-color: #8E8E93; color: white; {style_base.format(22, 12, 24, 100)} }} QPushButton:hover {{ background-color: #6D6D70; }} QPushButton:pressed {{ background-color: #48484A; }} QPushButton:disabled {{ background-color: #E5E5EA; color: #8E8E93; }}")

class ExportButton(ModernButton):
    def __init__(self, text: str = "导出会话") -> None:
        super().__init__(text, primary=False)
        self.setStyleSheet("""QPushButton { background-color: #34C759; color: white; border: none; border-radius: 18px; padding: 8px 16px; font-weight: 500; font-size: 12px; min-width: 80px; } QPushButton:hover { background-color: #28A745; } QPushButton:pressed { background-color: #1F8834; } QPushButton:disabled { background-color: #E5E5EA; color: #8E8E93; }""")
        self.setFixedSize(100, 36)

class ChatBubble(QFrame):
    def __init__(self, text: str, role_id: int, is_temporary: bool = False) -> None:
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
        bubble = QLabel(f"（说话人{self._role_id}）{self._text}")
        bubble.setWordWrap(True)
        bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bubble.setFont(QFont("微软雅黑", 11))
        if self._role_id == 1:
            bubble.setStyleSheet(f"background-color: {'#C7C7CC' if self._is_temporary else '#007AFF'}; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        elif self._role_id >= 2:
            bubble.setStyleSheet(f"background-color: {'#C7CCCA' if self._is_temporary else '#34C759'}; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        else:
            bubble.setStyleSheet("background-color: #F2F2F7; color: #8E8E93; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        layout.addWidget(bubble)
        if self._role_id != 1:
            layout.addStretch(1)
            
    def update_text(self, text: str):
        self._text = text
        if bubble := self.findChild(QLabel):
            bubble.setText(f"（说话人{self._role_id}）{text}")
            
    def set_complete(self):
        if self._is_temporary:
            self._is_temporary = False
            self._setup_ui()

class ChatDisplay(QScrollArea):
    def __init__(self) -> None:
        super().__init__()
        self._current_temp_bubble: Optional[ChatBubble] = None
        self._current_role_id: int = 1
        self._setup_ui()
        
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
        self.setStyleSheet("""QScrollArea { background-color: white; border: 1px solid #E5E5EA; border-radius: 10px; } QScrollBar:vertical { background-color: #F2F2F7; width: 8px; border-radius: 4px; } QScrollBar::handle:vertical { background-color: #C7C7CC; border-radius: 4px; min-height: 20px; } QScrollBar::handle:vertical:hover { background-color: #AEAEB2; }""")
        
    def clear(self) -> None:
        if self._current_temp_bubble:
            self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None
        while self._layout.count() > 1:
            if item := self._layout.takeAt(0):
                if widget := item.widget():
                    widget.deleteLater()
                    
    def add_message(self, text: str, role_id: int, is_temp: bool = False) -> None:
        if text.strip():
            bubble = ChatBubble(text.strip(), role_id, is_temporary=is_temp)
            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._auto_scroll()
            
    def update_temp_message(self, text: str, role_id: int):
        if not text.strip():
            return
        if self._current_temp_bubble is not None and self._current_role_id != role_id:
            self.complete_temp_message(self._current_temp_bubble._text)
        if self._current_temp_bubble is None or self._current_role_id != role_id:
            self._current_role_id = role_id
            self._current_temp_bubble = ChatBubble(text.strip(), role_id, True)
            self._layout.insertWidget(self._layout.count() - 1, self._current_temp_bubble)
        else:
            self._current_temp_bubble.update_text(text.strip())
        self._auto_scroll()
        
    def complete_temp_message(self, final_text: str):
        if self._current_temp_bubble is not None:
            if final_text.strip():
                if final_text[-1] not in '。，,.;；？！':
                    final_text += '。'
                self._current_temp_bubble.update_text(final_text)
                self._current_temp_bubble.set_complete()
            else:
                self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None
            self._auto_scroll()
            
    def add_system_message(self, text: str):
        label = QLabel(text)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("color: #8E8E93; font-size: 12px; padding: 5px; background: transparent;")
        self._layout.insertWidget(self._layout.count() - 1, label)
        self._auto_scroll()
        
    def _auto_scroll(self):
        QApplication.processEvents()
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


# --- 主应用窗口 ---
class SpeechRecognitionApp(QWidget):
    """主应用窗口，集成会话管理"""
    def __init__(self) -> None:
        super().__init__()
        # 核心组件
        self.session_manager = SessionManager(SESSIONS_DIR)
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._signals = SignalEmitter()
        
        # 状态变量
        self._current_session_id: Optional[str] = None
        self._is_stopping = False  # 添加停止标志
        
        self._init_ui()
        self._connect_signals()
        self._setup_waveform()
        
        # 启动时加载会话列表
        self._populate_session_list()

    def _init_ui(self) -> None:
        self.setWindowTitle("门诊医患对话数据采集（集成会话管理）")
        self.setGeometry(100, 100, 1000, 700)
        self.setStyleSheet("QWidget { background-color: #FFFFFF; font-family: '微软雅黑', sans-serif; }")

        # 主水平布局
        main_layout = QHBoxLayout(self)
        
        # 使用QSplitter创建可拖动分隔栏
        splitter = QSplitter(Qt.Horizontal)

        # --- 左侧栏：会话管理 ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 20, 10, 20)
        left_layout.setSpacing(10)
        
        session_title = QLabel("会话列表")
        session_title.setStyleSheet("font-size: 16px; font-weight: 600; color: #1D1D1F; padding-bottom: 5px;")
        
        self._session_list_widget = QListWidget()
        self._session_list_widget.setStyleSheet("QListWidget { border: 1px solid #E5E5EA; border-radius: 8px; } QListWidget::item { padding: 8px; } QListWidget::item:selected { background-color: #007AFF; color: white; }")
        
        session_btn_layout = QHBoxLayout()
        self._new_session_btn = ModernButton("新建会话", primary=True)
        self._delete_session_btn = ModernButton("删除会话", primary=False)
        session_btn_layout.addWidget(self._new_session_btn)
        session_btn_layout.addWidget(self._delete_session_btn)

        left_layout.addWidget(session_title)
        left_layout.addWidget(self._session_list_widget)
        left_layout.addLayout(session_btn_layout)

        # --- 右侧栏：识别界面 ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 20, 10, 20)
        right_layout.setSpacing(15)

        top_layout = QHBoxLayout()
        title = QLabel("门诊医患对话数据采集")
        title.setStyleSheet("font-size: 20px; font-weight: 600; color: #1D1D1F;")
        top_layout.addWidget(title)
        top_layout.addStretch(1)
        self._export_btn = ExportButton("导出 TXT")
        self._export_btn.setEnabled(False)
        top_layout.addWidget(self._export_btn)
        right_layout.addLayout(top_layout)
        
        self._waveform_widget = pg.PlotWidget()
        right_layout.addWidget(self._waveform_widget)
        self._chat_display = ChatDisplay()
        right_layout.addWidget(self._chat_display)
        self._status_label = QLabel("请从左侧选择或新建一个会话")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("color: #8E8E93; font-size: 12px;")
        right_layout.addWidget(self._status_label)
        
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        self._start_btn = ModernButton("开始录音", primary=True)
        self._start_btn.setEnabled(False)
        self._stop_btn = ModernButton("停止录音", primary=False)
        self._stop_btn.setEnabled(False)
        btn_layout.addWidget(self._start_btn)
        btn_layout.addSpacing(15)
        btn_layout.addWidget(self._stop_btn)
        btn_layout.addStretch(1)
        right_layout.addLayout(btn_layout)
        
        # --- 组合UI ---
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([250, 750])
        main_layout.addWidget(splitter)

    def _setup_waveform(self):
        self._waveform_widget.setBackground('#FFFFFF')
        self._waveform_widget.setYRange(-1, 1)
        self._waveform_widget.setFixedHeight(80)
        plot_item = self._waveform_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)
        self._waveform_widget.setMouseEnabled(x=False, y=False)
        self._waveform_widget.setStyleSheet("border: 1px solid #E5E5EA; border-radius: 8px;")
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._waveform_line = self._waveform_widget.plot(self._waveform_data, pen=pg.mkPen('#007AFF', width=1.5))
        self._recorder.set_waveform_callback(self._update_waveform)

    def _connect_signals(self) -> None:
        # 核心识别信号
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)
        
        # 会话管理UI信号
        self._new_session_btn.clicked.connect(self._create_new_session)
        self._delete_session_btn.clicked.connect(self._delete_selected_session)
        self._session_list_widget.currentItemChanged.connect(self._on_session_selection_changed)

        # 核心功能按钮信号
        self._start_btn.clicked.connect(self._start_recognition)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._export_btn.clicked.connect(self._export_conversation)

    def _populate_session_list(self) -> None:
        """从文件加载会话并填充到UI列表中"""
        self._session_list_widget.blockSignals(True)
        self._session_list_widget.clear()
        sessions = self.session_manager.list_sessions()
        for session in sessions:
            item = QListWidgetItem(f"创建于: {session['created_at']}")
            item.setData(Qt.UserRole, session['session_id'])
            self._session_list_widget.addItem(item)
        self._session_list_widget.blockSignals(False)

    def _create_new_session(self) -> None:
        """处理新建会话按钮点击"""
        new_session = self.session_manager.create_session()
        self._populate_session_list()
        for i in range(self._session_list_widget.count()):
            item = self._session_list_widget.item(i)
            if item.data(Qt.UserRole) == new_session['session_id']:
                self._session_list_widget.setCurrentItem(item)
                break
    
    def _delete_selected_session(self) -> None:
        """处理删除会话按钮点击"""
        current_item = self._session_list_widget.currentItem()
        if not current_item:
            QMessageBox.warning(self, "提示", "请先选择一个要删除的会话。")
            return

        reply = QMessageBox.question(self, "确认删除", "确定要永久删除这个会话吗？此操作无法撤销。",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        
        if reply == QMessageBox.Yes:
            session_id = current_item.data(Qt.UserRole)
            self.session_manager.delete_session(session_id)
            self._populate_session_list()
            self._chat_display.clear()
            self._current_session_id = None
            self._update_control_buttons_state()

    def _on_session_selection_changed(self, current_item: QListWidgetItem) -> None:
        """当列表选择项变化时，加载会话内容"""
        if self._stop_btn.isEnabled():
            self._stop_recognition()

        if not current_item:
            self._current_session_id = None
            self._chat_display.clear()
            self._update_control_buttons_state()
            return
            
        session_id = current_item.data(Qt.UserRole)
        self._current_session_id = session_id
        
        print(f"加载会话: {session_id}")
        session_data = self.session_manager.load_session(session_id)
        
        self._chat_display.clear()
        if session_data and "records" in session_data:
            for record in session_data["records"]:
                role_text = record.get("role", "系统")
                role_id = 0
                if "说话人" in role_text:
                    try:
                        role_id = int(role_text.replace("说话人", ""))
                    except:
                        pass
                
                if "===" in record.get("text", ""):
                    self._chat_display.add_system_message(f"[{record.get('timestamp')}] {record.get('text')}")
                else:
                    self._chat_display.add_message(record.get("text", ""), role_id)
        
        self._update_control_buttons_state()
        self._status_label.setText(f"已加载会话: {session_id}")

    def _update_control_buttons_state(self) -> None:
        """根据当前状态更新右侧按钮的可用性"""
        is_session_selected = self._current_session_id is not None
        is_recording = self._stop_btn.isEnabled()

        self._start_btn.setEnabled(is_session_selected and not is_recording and not self._is_stopping)
        self._stop_btn.setEnabled(is_session_selected and is_recording and not self._is_stopping)
        self._export_btn.setEnabled(is_session_selected and not is_recording and not self._is_stopping)
        self._delete_session_btn.setEnabled(is_session_selected and not is_recording and not self._is_stopping)

    def _initialize_session(self) -> bool:
        try:
            if not APP_ID or not API_KEY:
                raise ValueError(".env 文件中 APP_ID 或 API_KEY 未配置")
            self._listener = AsrListener(self._signals)
            self._client = RtasrClient(app_id=APP_ID, api_key=API_KEY, role_type=2, pd="medical", vad_mdn=1000, lang="cn")
            self._client.callback = self._listener
            return True
        except Exception as e:
            self._update_status(f"初始化失败: {e}")
            traceback.print_exc()
            return False

    def _start_recognition(self) -> None:
        if not self._current_session_id:
            self._update_status("错误：没有选中的会话")
            return
        if not self._initialize_session():
            return
        
        self._is_stopping = False
        success, message = self._recorder.start(self._client, self._listener)
        if success:
            self._stop_btn.setEnabled(True)
            self._update_control_buttons_state()
            self._update_status(message)
        else:
            self._update_status(message)

    def _stop_recognition(self) -> None:
        """安全地停止录音，不退出程序"""
        if self._is_stopping:  # 防止重复调用
            return
            
        self._is_stopping = True
        self._update_status("正在停止录音...")
        
        # 禁用所有按钮避免重复操作
        self._stop_btn.setEnabled(False)
        self._start_btn.setEnabled(False)
        
        try:
            self._recorder.stop()
            self._client = None
            self._listener = None
            self._update_status("已停止")
        except Exception as e:
            print(f"停止录音时出错: {e}")
            self._update_status(f"停止出错: {e}")
        finally:
            self._is_stopping = False
            self._update_control_buttons_state()

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        """将记录实时保存到JSON文件"""
        if not self._current_session_id:
            return

        role_name = "系统" if role_id == 0 else f"说话人{role_id}"
        
        record = {
            "timestamp": timestamp,
            "role": role_name,
            "text": text
        }
        
        self.session_manager.add_record_to_session(self._current_session_id, record)
        print(f"记录已保存到 {self._current_session_id}: {timestamp} | {role_name} | {text}")

    def _export_conversation(self) -> None:
        """导出当前选中的会话为TXT文件"""
        if not self._current_session_id:
            QMessageBox.warning(self, "提示", "请先选择一个要导出的会話。")
            return
        
        session_data = self.session_manager.load_session(self._current_session_id)
        if not session_data or not session_data.get("records"):
            QMessageBox.information(self, "提示", "当前会话没有记录可导出。")
            return

        default_filename = f"{self._current_session_id}.txt"
        file_path, _ = QFileDialog.getSaveFileName(self, "导出当前会话", default_filename, "Text Files (*.txt);;All Files (*)")
        if not file_path:
            return

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(f"=== 对话记录 - {session_data.get('session_id')} ===\n")
                f.write(f"创建时间：{session_data.get('created_at')}\n")
                f.write("=" * 50 + "\n\n")
                for record in session_data["records"]:
                    f.write(f"[{record['timestamp']}] {record['role']}：{record['text']}\n")
            self._chat_display.add_system_message(f"会话已导出至:\n{file_path}")
        except Exception as e:
            self._chat_display.add_system_message(f"导出失败: {e}")

    # --- 其他信号处理方法 (UI更新) ---
    def _on_recognition_start(self, _: dict) -> None:
        self._chat_display.add_system_message("开始识别...")
        
    def _on_result_change(self, text: str, role_id: int) -> None:
        self._chat_display.update_temp_message(text, role_id)
        
    def _on_sentence_end(self, text: str, role_id: int) -> None:
        self._chat_display.complete_temp_message(text)
    
    def _on_recognition_complete(self, _: dict) -> None:
        """识别完成时只停止录音，不退出程序"""
        self._chat_display.add_system_message("识别完成")
        # 只停止录音，不退出程序
        if not self._is_stopping:
            self._stop_recognition()
        
    def _on_recognition_error(self, response: dict) -> None:
        self._chat_display.add_system_message(f"识别失败: {response.get('message', '未知错误')}")
        if not self._is_stopping:
            self._stop_recognition()
        
    def _update_status(self, message: str) -> None:
        self._status_label.setText(message)
        
    def _update_waveform(self, data: np.ndarray) -> None:
        self._waveform_line.setData(data)
    
    def closeEvent(self, event) -> None:
        """窗口关闭时清理资源"""
        if self._stop_btn.isEnabled():
            self._stop_recognition()
        event.accept()

def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()