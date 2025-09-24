import sys
import threading
import time
import json
import datetime
import os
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

# 检查是否安装了必要的库，如果没有，提供安装提示
try:
    from xfyunsdkspeech.rtasr_client import RtasrClient, RtasrCallback
    from dotenv import load_dotenv
except ImportError as e:
    print(f"错误：缺少必要的库 '{e.name}'。")
    print("请使用以下命令安装：")
    print("pip install PyQt5 pyqtgraph numpy pyaudio python-dotenv xfyunsdkspeech")
    sys.exit(1)


import hmac
import base64
import hashlib

# --- 新增：会话存储目录 ---
SESSION_DIR = "sessions"


# 加载环境变量
load_dotenv()

# 讯飞配置
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')
API_SECRET = os.getenv('API_SECRET') # 假设 .env 文件中也有 API_SECRET

# 音频参数
CHUNK_SIZE = 1280
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
WAVEFORM_BUFFER_SIZE = 2048
AUDIO_SEND_INTERVAL = 0.04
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
                    print(f"发射中间结果：{full_text}（角色{current_role}）")
                
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    self._signals.end_signal.emit(full_text, current_role)
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id
                    self._segment_ended[seg_id] = True
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                    print(f"发射最终结果：{full_text}（角色{current_role}，时间：{current_time}）")
                
                elif result_type == "0" and self._segment_ended[seg_id]:
                    print(f"忽略重复的最终结果：{full_text}（segment {seg_id} 已结束）")
                
                elif result_type == "2":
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
        self._listener: Optional[AsrListener] = None
        self._thread: Optional[threading.Thread] = None
        self._waveform_data: np.ndarray = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._data_callback: Optional[Callable[[np.ndarray], None]] = None
        self._generator: Optional[Generator] = None
        self._last_send_time: float = 0.0

    def set_waveform_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self._data_callback = callback

    def start(self, client: RtasrClient, listener: AsrListener) -> Tuple[bool, str]:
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

            self._generator = client.stream(self._stream)
            
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()

            self._result_thread = threading.Thread(target=self._process_results, daemon=True)
            self._result_thread.start()

            device_info = self._pyaudio.get_default_input_device_info()
            device_name = device_info.get('name', '未知设备')
            return True, f"录音开始 - 设备: {device_name}"
        except Exception as e:
            return False, f"录音启动失败: {str(e)}"

    def _record_loop(self) -> None:
        try:
            while self._is_recording and self._stream and self._stream.is_active():
                current_time = time.time()
                if current_time - self._last_send_time > UPLOAD_TIMEOUT:
                    error_msg = f"音频上传超时（超过{UPLOAD_TIMEOUT}秒）"
                    print(error_msg)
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

                if self._data_callback:
                    self._data_callback(self._waveform_data.copy())

                self._last_send_time = current_time
                time.sleep(AUDIO_SEND_INTERVAL)
        except Exception as e:
            print(f"录音错误: {e}")
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"录音错误: {str(e)}"})

    def _process_results(self) -> None:
        if not self._generator or not self._listener:
            return
        try:
            for result in self._generator:
                if not self._is_recording:
                    break
                if result:
                    self._listener.chunk(result)
                time.sleep(0.001)
        except Exception as e:
            print(f"处理结果错误: {e}")
            if self._listener and hasattr(self._listener, '_signals'):
                self._listener._signals.error_signal.emit({"message": f"处理结果错误: {str(e)}"})

    def stop(self) -> None:
        self._is_recording = False
        try:
            if self._client and hasattr(self._client, 'send'):
                end_signal = json.dumps({"end": True}).encode('utf-8')
                self._client.send(end_signal)
                print("已发送结束标识")
        except Exception as e:
            print(f"发送结束标识错误: {e}")

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        
        if hasattr(self, '_result_thread') and self._result_thread and self._result_thread.is_alive():
            self._result_thread.join(timeout=1.0)

        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._pyaudio:
            self._pyaudio.terminate()
        print("录音停止")

    def is_recording(self) -> bool:
        return self._is_recording

class ModernButton(QPushButton):
    """自定义按钮样式"""
    def __init__(self, text: str, primary: bool = True, icon: Optional[QIcon] = None) -> None:
        super().__init__(text)
        self._primary = primary
        if icon:
            self.setIcon(icon)
            self.setIconSize(QSize(16, 16))
        self._setup_style()

    def _setup_style(self) -> None:
        base_style = """
            QPushButton {{
                border: none; border-radius: 22px; padding: 12px 24px;
                font-weight: 500; font-size: 14px; min-width: 120px;
            }}
            QPushButton:disabled {{ background-color: #E5E5EA; color: #8E8E93; }}
        """
        if self._primary:
            style = base_style + """
                QPushButton {{ background-color: #007AFF; color: white; }}
                QPushButton:hover {{ background-color: #0056CC; }}
                QPushButton:pressed {{ background-color: #004999; padding: 13px 25px 11px 23px; }}
            """
        else:
            style = base_style + """
                QPushButton {{ background-color: #8E8E93; color: white; }}
                QPushButton:hover {{ background-color: #6D6D70; }}
                QPushButton:pressed {{ background-color: #48484A; padding: 13px 25px 11px 23px; }}
            """
        self.setStyleSheet(style)


class ExportButton(ModernButton):
    """导出按钮自定义样式"""
    def __init__(self, text: str = "导出会话") -> None:
        super().__init__(text, primary=False)
        self.setStyleSheet("""
            QPushButton {{
                background-color: #34C759; color: white; border: none;
                border-radius: 18px; padding: 8px 16px; font-weight: 500;
                font-size: 12px; min-width: 80px;
            }}
            QPushButton:hover {{ background-color: #28A745; }}
            QPushButton:pressed {{ background-color: #1F8834; padding: 9px 17px 7px 15px; }}
            QPushButton:disabled {{ background-color: #E5E5EA; color: #8E8E93; }}
        """)
        self.setFixedSize(100, 36)

# ... (ChatBubble class remains unchanged) ...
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
        bubble_text = f"（说话人{self._role_id}）{self._text}" if self._role_id > 0 else self._text
        bubble = QLabel(bubble_text)
        bubble.setWordWrap(True)
        bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bubble.setFont(QFont("微软雅黑", 11))

        # 根据角色ID设置不同样式
        if self._role_id == 1:  # 角色1 - 蓝色
            color = "#C7C7CC" if self._is_temporary else "#007AFF"
        elif self._role_id >= 2:  # 角色2+ - 绿色
            color = "#C7CCCA" if self._is_temporary else "#34C759"
        else:  # 系统消息
            color = "#F2F2F7"
        
        text_color = "white" if self._role_id > 0 else "#8E8E93"

        bubble.setStyleSheet(f"""
            QLabel {{
                background-color: {color};
                color: {text_color};
                border-radius: 18px;
                padding: 10px 14px;
                margin: 2px;
            }}
        """)
        
        layout.addWidget(bubble)

        if self._role_id != 1:
            layout.addStretch(1)

    def update_text(self, text: str) -> None:
        """更新气泡文本"""
        self._text = text
        bubble = self.findChild(QLabel)
        if bubble:
            bubble_text = f"（说话人{self._role_id}）{text}" if self._role_id > 0 else text
            bubble.setText(bubble_text)
            # 自适应宽度调整（简化）
            bubble.adjustSize()

    def set_complete(self) -> None:
        """标记为完成状态，更新样式"""
        if self._is_temporary:
            self._is_temporary = False
            self._setup_ui() # 重新应用样式
# ... (ChatDisplay class needs a clear method) ...
class ChatDisplay(QScrollArea):
    """聊天显示区域，负责展示识别结果"""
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
        self.setStyleSheet("""
            QScrollArea { background-color: white; border: 1px solid #E5E5EA; border-radius: 10px; }
            QScrollBar:vertical { background-color: #F2F2F7; width: 8px; border-radius: 4px; }
            QScrollBar::handle:vertical { background-color: #C7C7CC; border-radius: 4px; min-height: 20px; }
            QScrollBar::handle:vertical:hover { background-color: #AEAEB2; }
        """)

    def add_message(self, text: str, role_id: int) -> None:
        if text.strip():
            bubble = ChatBubble(text.strip(), role_id, is_temporary=False)
            self._layout.insertWidget(self._layout.count() - 1, bubble)
            self._auto_scroll()

    def update_temp_message(self, text: str, role_id: int) -> None:
        if not text.strip(): return
        if self._current_temp_bubble and self._current_role_id != role_id:
            self.complete_temp_message(self._current_temp_bubble._text) # type: ignore
        
        if self._current_temp_bubble is None or self._current_role_id != role_id:
            self._current_role_id = role_id
            self._current_temp_bubble = ChatBubble(text.strip(), role_id, is_temporary=True)
            self._layout.insertWidget(self._layout.count() - 1, self._current_temp_bubble)
        else:
            self._current_temp_bubble.update_text(text.strip())
        self._auto_scroll()

    def complete_temp_message(self, final_text: str) -> None:
        if self._current_temp_bubble:
            if final_text.strip():
                if final_text[-1] not in '。，,.;；？！':
                    final_text += '。'
                self._current_temp_bubble.update_text(final_text)
                self._current_temp_bubble.set_complete()
            else:
                self._layout.removeWidget(self._current_temp_bubble)
                self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None
            self._auto_scroll()

    def add_system_message(self, text: str) -> None:
        self.add_message(text, 0)

    def clear(self) -> None:
        """清空所有聊天气泡"""
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self._current_temp_bubble = None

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
        self._current_session_start_time: Optional[datetime.datetime] = None
        self._is_viewing_history = False

        self._init_ui()
        self._connect_signals()
        self._setup_client()
        self._load_sessions()

    def _init_ui(self) -> None:
        """初始化UI，采用左右布局"""
        self.setWindowTitle("门诊医患对话数据采集（讯飞版-带会话管理）")
        self.setGeometry(200, 200, 1100, 700)
        self.setStyleSheet("QWidget { background-color: #F2F2F7; }")

        main_layout = QHBoxLayout(self)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(15, 15, 15, 15)

        # --- 左侧面板：会话列表 ---
        left_panel = self._create_left_panel()
        main_layout.addWidget(left_panel, 1) # 占比 1

        # --- 右侧面板：主功能区 ---
        right_panel = self._create_right_panel()
        main_layout.addWidget(right_panel, 3) # 占比 3

    def _create_left_panel(self) -> QWidget:
        """创建左侧的会话列表面板"""
        panel = QWidget()
        panel.setStyleSheet("QWidget { background-color: #FFFFFF; border-radius: 10px; }")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 15, 10, 15)
        layout.setSpacing(10)

        title = QLabel("会话列表")
        title.setFont(QFont("微软雅黑", 14, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #1D1D1F; padding-bottom: 5px;")
        layout.addWidget(title)
        
        # 分割线
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setStyleSheet("border: 1px solid #E5E5EA;")
        layout.addWidget(line)

        self._session_list_widget = QListWidget()
        self._session_list_widget.setStyleSheet("""
            QListWidget { border: none; font-size: 13px; }
            QListWidget::item { padding: 10px 15px; }
            QListWidget::item:selected { background-color: #007AFF; color: white; border-radius: 5px; }
            QListWidget::item:hover { background-color: #F2F2F7; border-radius: 5px; }
        """)
        self._session_list_widget.itemClicked.connect(self._on_session_selected)
        layout.addWidget(self._session_list_widget)

        return panel

    def _create_right_panel(self) -> QWidget:
        """创建右侧的主功能面板"""
        panel = QWidget()
        panel.setStyleSheet("QWidget { background-color: #FFFFFF; border-radius: 10px; }")
        layout = QVBoxLayout(panel)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 15, 20, 20)

        # 顶部布局
        top_layout = QHBoxLayout()
        self._right_panel_title = QLabel("实时语音转写")
        self._right_panel_title.setFont(QFont("微软雅黑", 16, QFont.Bold))
        self._right_panel_title.setStyleSheet("color: #1D1D1F;")
        top_layout.addWidget(self._right_panel_title)
        top_layout.addStretch(1)
        self._export_btn = ExportButton("导出会话")
        self._export_btn.clicked.connect(self._export_conversation)
        self._export_btn.setEnabled(False)
        top_layout.addWidget(self._export_btn)
        layout.addLayout(top_layout)

        # 波形显示
        self._waveform_widget = pg.PlotWidget()
        self._setup_waveform_style()
        self._setup_waveform()
        layout.addWidget(self._waveform_widget)

        # 聊天显示
        self._chat_display = ChatDisplay()
        layout.addWidget(self._chat_display, 1) # 占据大部分空间

        # 状态标签
        self._status_label = QLabel("准备就绪")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("color: #8E8E93; font-size: 12px;")
        layout.addWidget(self._status_label)

        # 控制按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        self._start_btn = ModernButton("创建新会话", primary=True)
        self._start_btn.clicked.connect(self._start_recognition)
        btn_layout.addWidget(self._start_btn)
        btn_layout.addSpacing(15)
        self._stop_btn = ModernButton("停止录音", primary=False)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._stop_btn.setEnabled(False)
        btn_layout.addWidget(self._stop_btn)
        btn_layout.addStretch(1)
        layout.addLayout(btn_layout)
        
        return panel
    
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
        self._waveform_widget.setStyleSheet("border: 1px solid #E5E5EA; border-radius: 8px;")

    def _setup_waveform(self) -> None:
        self._waveform_line = self._waveform_widget.plot(np.zeros(WAVEFORM_BUFFER_SIZE), pen=pg.mkPen('#007AFF', width=1.5))
        self._recorder.set_waveform_callback(self._update_waveform)

    def _update_waveform(self, data: np.ndarray) -> None:
        self._waveform_line.setData(data)

    def _connect_signals(self) -> None:
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)

    def _setup_client(self) -> None:
        try:
            if not all([APP_ID, API_KEY, API_SECRET]):
                 raise ValueError("请在 .env 文件中配置 APP_ID, API_KEY 和 API_SECRET")
            
            self._listener = AsrListener(self._signals)
            self._client = RtasrClient(
                app_id=APP_ID,
                api_key=API_KEY,
                api_secret=API_SECRET,
                role_type=2,
                pd="medical",
                vad_eos=1500, # 增加静默超时
                lang="cn"
            )
            self._client.callback = self._listener
            self._update_status("讯飞客户端初始化完成")
        except Exception as e:
            self._update_status(f"初始化失败: {str(e)}")
            self._start_btn.setEnabled(False)

    # --- 会话管理逻辑 ---
    
    def _load_sessions(self) -> None:
        """加载并显示所有历史会话"""
        self._session_list_widget.clear()
        os.makedirs(SESSION_DIR, exist_ok=True)
        
        try:
            session_files = [f for f in os.listdir(SESSION_DIR) if f.endswith('.json')]
            session_files.sort(reverse=True) # 最新会话在顶部
            
            for filename in session_files:
                file_path = os.path.join(SESSION_DIR, filename)
                try:
                    # 从文件名解析时间
                    ts_str = filename.replace('session_', '').replace('.json', '')
                    dt_obj = datetime.datetime.strptime(ts_str, '%Y%m%d_%H%M%S')
                    display_text = dt_obj.strftime('%Y-%m-%d %H:%M:%S')
                    
                    item = QListWidgetItem(display_text)
                    item.setData(Qt.UserRole, file_path) # 存储文件路径
                    self._session_list_widget.addItem(item)
                except (ValueError, IndexError):
                    print(f"无法解析文件名: {filename}")
                    
        except Exception as e:
            self._update_status(f"加载历史会话失败: {e}")

    def _on_session_selected(self, item: QListWidgetItem) -> None:
        """当用户点击会话列表中的条目时"""
        if self._recorder.is_recording():
            self._update_status("请先停止当前录音，再查看历史会话")
            return

        file_path = item.data(Qt.UserRole)
        if file_path:
            self._is_viewing_history = True
            self._display_session(file_path)

    def _display_session(self, file_path: str) -> None:
        """读取会话文件并显示内容"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
            
            self._chat_display.clear()
            records = session_data.get("records", [])
            for timestamp, role_id, text in records:
                self._chat_display.add_message(text, role_id)

            self._right_panel_title.setText(f"历史会话: {os.path.basename(file_path)}")
            self._update_status("正在查看历史会话")
            self._start_btn.setEnabled(True) # 允许创建新会话
            self._stop_btn.setEnabled(False)
            self._export_btn.setEnabled(True)

        except Exception as e:
            self._update_status(f"加载会话失败: {e}")

    def _save_current_session(self) -> None:
        """将会话记录保存到JSON文件"""
        if not self._conversation_records or not self._current_session_start_time:
            print("没有会话记录可保存。")
            return
            
        filename = f"session_{self._current_session_start_time.strftime('%Y%m%d_%H%M%S')}.json"
        file_path = os.path.join(SESSION_DIR, filename)

        session_data = {
            "start_time": self._current_session_start_time.isoformat(),
            "end_time": datetime.datetime.now().isoformat(),
            "record_count": len(self._conversation_records),
            "records": self._conversation_records
        }
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, ensure_ascii=False, indent=4)
            self._update_status(f"会话已保存至 {filename}")
        except Exception as e:
            self._update_status(f"保存会话失败: {e}")
        finally:
            self._load_sessions() # 刷新列表
            
    # --- 识别控制逻辑 ---

    def _start_recognition(self) -> None:
        if not self._client or not self._listener:
            self._update_status("识别器或监听器未初始化")
            return
        
        # 创建一个新会话
        self._is_viewing_history = False
        self._chat_display.clear()
        self._conversation_records.clear()
        self._current_session_start_time = datetime.datetime.now()
        
        # 在UI上添加一个临时条目
        item = QListWidgetItem("▶️ 正在录音...")
        item.setForeground(Qt.red)
        self._session_list_widget.insertItem(0, item)
        self._session_list_widget.setCurrentRow(0)
        self._right_panel_title.setText("实时语音转写")

        try:
            success, message = self._recorder.start(self._client, self._listener)
            if success:
                self._start_btn.setEnabled(False)
                self._stop_btn.setEnabled(True)
                self._export_btn.setEnabled(False) # 录音时禁用导出
                self._update_status(message)
            else:
                self._update_status(message)
                self._load_sessions() # 失败则移除临时条目
        except Exception as e:
            self._update_status(f"启动失败: {str(e)}")
            self._load_sessions() # 失败则移除临时条目

    def _stop_recognition(self) -> None:
        try:
            self._recorder.stop()
            self._start_btn.setEnabled(True)
            self._stop_btn.setEnabled(False)
            self._update_status("已停止")
            
            # 保存会话并刷新列表
            self._save_current_session()
            
            if len(self._conversation_records) > 2: # 会话开始/结束也算
                self._export_btn.setEnabled(True)
        except Exception as e:
            self._update_status(f"停止失败: {str(e)}")

    # --- 信号处理槽函数 ---
    
    def _on_recognition_start(self, _: dict) -> None:
        self._chat_display.add_system_message("连接成功，开始识别...")
    
    def _on_result_change(self, current_text: str, role_id: int) -> None:
        if current_text.strip():
            self._chat_display.update_temp_message(current_text, role_id)

    def _on_sentence_end(self, full_sentence: str, role_id: int) -> None:
        if full_sentence.strip():
            self._chat_display.complete_temp_message(full_sentence)
        else:
            self._chat_display.clear_temp_message()

    def _on_recognition_complete(self, _: dict) -> None:
        self._chat_display.add_system_message("识别完成")
        self._stop_recognition()

    def _on_recognition_error(self, response: dict) -> None:
        error_msg = response.get('message', '未知错误')
        self._chat_display.add_system_message(f"识别失败: {error_msg}")
        self._stop_recognition()

    def _update_status(self, message: str) -> None:
        self._status_label.setText(message)
        print(f"状态: {message}")

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        """新增会话记录到内存列表"""
        self._conversation_records.append((timestamp, role_id, text))
        print(f"添加记录：{timestamp} | 角色{role_id} | {text}")

    def _export_conversation(self) -> None:
        """导出会话记录为TXT文件"""
        records_to_export = []
        default_filename_prefix = "医患对话记录"

        if self._is_viewing_history:
            # 导出当前查看的历史会话
            current_item = self._session_list_widget.currentItem()
            if not current_item:
                self._update_status("请先选择一个历史会话")
                return
            file_path = current_item.data(Qt.UserRole)
            with open(file_path, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
                records_to_export = session_data.get("records", [])
            default_filename_prefix = os.path.basename(file_path).replace('.json', '')
        else:
            # 导出当前录制的会话
            records_to_export = self._conversation_records
        
        if not records_to_export:
            self._chat_display.add_system_message("无会话记录可导出")
            return

        default_filename = f"{default_filename_prefix}_{datetime.datetime.now().strftime('%Y%m%d')}.txt"
        file_path, _ = QFileDialog.getSaveFileName(self, "导出会话记录", default_filename, "Text Files (*.txt);;All Files (*)")
        if not file_path: return

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write("=== 门诊医患对话记录 ===\n")
                f.write(f"创建时间：{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                
                for timestamp, role_id, text in records_to_export:
                    role_name = "系统" if role_id == 0 else f"说话人{role_id}"
                    f.write(f"[{timestamp}] {role_name}：{text}\n")
            
            success_msg = f"会话记录已导出至：\n{file_path}"
            self._chat_display.add_system_message(success_msg)
        except Exception as e:
            self._chat_display.add_system_message(f"导出失败：{str(e)}")

    def closeEvent(self, event) -> None:
        if self._recorder.is_recording():
            self._stop_recognition()
        event.accept()

def main() -> None:
    # 检查环境变量
    if not all([APP_ID, API_KEY, API_SECRET]):
        print("错误：环境变量 APP_ID, API_KEY, API_SECRET 未设置。")
        print("请创建一个名为 .env 的文件，并填入以下内容：")
        print("APP_ID=你的AppID")
        print("API_KEY=你的APIKey")
        print("API_SECRET=你的APISecret")
        # 为方便用户，直接创建一个示例 .env 文件
        if not os.path.exists('.env'):
            with open('.env', 'w') as f:
                f.write("APP_ID=\n")
                f.write("API_KEY=\n")
                f.write("API_SECRET=\n")
            print("\n已为您创建一个 .env 模板文件，请填写后重新运行程序。")
        sys.exit(1)

    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()