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
# 重新引入您原始代码中必要的加密库
import hmac
import base64
import hashlib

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

try:
    from xfyunsdkspeech.rtasr_client import RtasrClient, RtasrCallback
    from dotenv import load_dotenv
except ImportError as e:
    print(f"错误：缺少必要的库 '{e.name}'。")
    print("请在终端或命令行中运行以下命令来安装所有依赖：")
    print("pip install PyQt5 pyqtgraph numpy pyaudio python-dotenv xfyunsdkspeech")
    sys.exit(1)

# --- 会话存储目录 ---
SESSION_DIR = "sessions"

# 加载环境变量
load_dotenv()

# 讯飞配置 (严格按照您的要求，仅使用 APP_ID 和 API_KEY)
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')

# 音频参数
CHUNK_SIZE = 1280
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
WAVEFORM_BUFFER_SIZE = 2048
AUDIO_SEND_INTERVAL = 0.04
UPLOAD_TIMEOUT = 15.0


class SignalEmitter(QObject):
    """线程安全的信号发射器，用于ASR事件（保持原样）"""
    start_signal = pyqtSignal(dict)
    begin_signal = pyqtSignal(dict)
    change_signal = pyqtSignal(str, int)
    end_signal = pyqtSignal(str, int)
    complete_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(dict)
    status_signal = pyqtSignal(str)
    new_message_signal = pyqtSignal(str, int, str)


class AsrListener(RtasrCallback):
    """讯飞ASR回调处理器（保持原样）"""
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
                full_text, role_ids = "", []
                if seg_id not in self._segment_ended: self._segment_ended[seg_id] = False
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
                if not full_text: return
                current_role = self._current_role
                for rl in role_ids:
                    if rl != 0: current_role = rl; self._current_role = rl; break
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                if result_type == "1": self._signals.change_signal.emit(full_text, current_role)
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    self._signals.end_signal.emit(full_text, current_role)
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id; self._segment_ended[seg_id] = True
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                elif result_type == "2":
                    self._signals.complete_signal.emit(data)
                    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self._signals.new_message_signal.emit("=== 会话结束 ===", 0, end_time)
        except Exception as e:
            self._signals.error_signal.emit({"message": f"核心解析错误: {str(e)}"})

class AudioRecorder:
    """音频录制器（保持原样）"""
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

    def set_waveform_callback(self, callback: Callable[[np.ndarray], None]) -> None: self._data_callback = callback
    def is_recording(self) -> bool: return self._is_recording

    def start(self, client: RtasrClient, listener: AsrListener) -> Tuple[bool, str]:
        try:
            self._client, self._listener, self._is_recording = client, listener, True
            self._pyaudio = pyaudio.PyAudio()
            self._stream = self._pyaudio.open(format=AUDIO_FORMAT, channels=CHANNELS, rate=SAMPLE_RATE, input=True, frames_per_buffer=CHUNK_SIZE)
            self._generator = client.stream(self._stream)
            self._thread = threading.Thread(target=self._record_loop, daemon=True); self._thread.start()
            self._result_thread = threading.Thread(target=self._process_results, daemon=True); self._result_thread.start()
            return True, f"录音开始"
        except Exception as e: return False, f"录音启动失败: {str(e)}"

    def _record_loop(self) -> None:
        last_send_time = time.time()
        while self._is_recording and self._stream and self._stream.is_active():
            if time.time() - last_send_time > UPLOAD_TIMEOUT:
                if self._listener: self._listener._signals.error_signal.emit({"message": "音频上传超时"})
                self.stop()
                return
            data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
            audio_data = np.frombuffer(data, dtype=np.int16)
            normalized = audio_data.astype(np.float32) / 32768.0
            shift_size = len(normalized)
            self._waveform_data[:-shift_size] = self._waveform_data[shift_size:]
            self._waveform_data[-shift_size:] = normalized
            if self._data_callback: self._data_callback(self._waveform_data.copy())
            last_send_time = time.time()
            time.sleep(AUDIO_SEND_INTERVAL)

    def _process_results(self) -> None:
        if not self._generator or not self._listener: return
        try:
            for result in self._generator:
                if not self._is_recording: break
                if result: self._listener.chunk(result)
        except Exception as e:
            if self._listener: self._listener._signals.error_signal.emit({"message": f"处理结果错误: {str(e)}"})

    def stop(self) -> None:
        if not self._is_recording: return
        self._is_recording = False
        try:
            if self._client: self._client.send(json.dumps({"end": True}).encode('utf-8'))
        except Exception as e: print(f"发送结束标识错误: {e}")
        if self._thread: self._thread.join(timeout=1.0)
        if hasattr(self, '_result_thread'): self._result_thread.join(timeout=1.0)
        if self._stream: self._stream.stop_stream(); self._stream.close()
        if self._pyaudio: self._pyaudio.terminate()

# ... ModernButton, ExportButton, ChatBubble, ChatDisplay 类均保持不变 ...
class ModernButton(QPushButton):
    def __init__(self, text: str, primary: bool = True):
        super().__init__(text)
        base_style = "border: none; border-radius: 22px; padding: 12px 24px; font-weight: 500; font-size: 14px; min-width: 120px;"
        disabled_style = "QPushButton:disabled { background-color: #E5E5EA; color: #8E8E93; }"
        if primary: style = "background-color: #007AFF; color: white;} QPushButton:hover {background-color: #0056CC;} QPushButton:pressed {background-color: #004999;"
        else: style = "background-color: #8E8E93; color: white;} QPushButton:hover {background-color: #6D6D70;} QPushButton:pressed {background-color: #48484A;"
        self.setStyleSheet(f"QPushButton {{ {base_style} {style} }} {disabled_style}")
class ExportButton(ModernButton):
    def __init__(self, text: str = "导出会话"):
        super().__init__(text, primary=False)
        self.setStyleSheet("QPushButton {background-color: #34C759; color: white; border-radius: 18px; padding: 8px 16px; font-size: 12px; min-width: 80px;} QPushButton:hover {background-color: #28A745;} QPushButton:disabled {background-color: #E5E5EA; color: #8E8E93;}")
        self.setFixedSize(100, 36)
class ChatBubble(QFrame):
    def __init__(self, text: str, role_id: int, is_temporary: bool = False):
        super().__init__(); self._text, self._role_id, self._is_temporary = text, role_id, is_temporary; self._setup_ui()
    def _setup_ui(self):
        layout = QHBoxLayout(self); layout.setContentsMargins(10, 5, 10, 5)
        if self._role_id == 1: layout.addStretch(1)
        bubble = QLabel(f"（说话人{self._role_id}）{self._text}" if self._role_id > 0 else self._text)
        bubble.setWordWrap(True); bubble.setTextInteractionFlags(Qt.TextSelectableByMouse); bubble.setFont(QFont("微软雅黑", 11))
        color = {1: "#C7C7CC", 2: "#C7CCCA"}.get(self._role_id) if self._is_temporary else {1: "#007AFF", 2: "#34C759", 0: "#F2F2F7"}.get(self._role_id, "#34C759")
        bubble.setStyleSheet(f"background-color: {color}; color: {'white' if self._role_id > 0 else '#8E8E93'}; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        layout.addWidget(bubble)
        if self._role_id != 1: layout.addStretch(1)
    def update_text(self, text: str): self.findChild(QLabel).setText(f"（说话人{self._role_id}）{text}" if self._role_id > 0 else text)
    def set_complete(self):
        if self._is_temporary: self._is_temporary = False; [self.layout().itemAt(i).widget().deleteLater() for i in reversed(range(self.layout().count()))]; self._setup_ui()
class ChatDisplay(QScrollArea):
    def __init__(self): super().__init__(); self._current_temp_bubble: Optional[ChatBubble] = None; self._current_role_id: int = 1; self._setup_ui()
    def _setup_ui(self): self.setWidgetResizable(True); self.setStyleSheet("QScrollArea { background-color: white; border: 1px solid #E5E5EA; border-radius: 10px; }"); self._container = QWidget(); self._layout = QVBoxLayout(self._container); self._layout.addStretch(1); self.setWidget(self._container)
    def add_message(self, text: str, role_id: int): bubble = ChatBubble(text.strip(), role_id); self._layout.insertWidget(self._layout.count() - 1, bubble); self._auto_scroll()
    def update_temp_message(self, text: str, role_id: int):
        if not text.strip(): return
        if self._current_temp_bubble and self._current_role_id != role_id: self.complete_temp_message(self._current_temp_bubble._text)
        if not self._current_temp_bubble or self._current_role_id != role_id: self._current_role_id = role_id; self._current_temp_bubble = ChatBubble(text.strip(), role_id, True); self._layout.insertWidget(self._layout.count() - 1, self._current_temp_bubble)
        else: self._current_temp_bubble.update_text(text.strip())
        self._auto_scroll()
    def complete_temp_message(self, final_text: str):
        if self._current_temp_bubble:
            if final_text.strip(): self._current_temp_bubble.update_text(final_text + ('。' if final_text[-1] not in '。，,.;；？！' else '')); self._current_temp_bubble.set_complete()
            else: self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None; self._auto_scroll()
    def add_system_message(self, text: str): self.add_message(text, 0)
    def clear(self): [self._layout.takeAt(0).widget().deleteLater() for _ in range(self._layout.count() - 1)]; self._current_temp_bubble = None
    def _auto_scroll(self): self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())

class SpeechRecognitionApp(QWidget):
    """主应用窗口，集成会话管理"""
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
        self.setWindowTitle("门诊医患对话数据采集 (仅APP_ID/API_KEY版)")
        self.setGeometry(200, 200, 1100, 700)
        self.setStyleSheet("QWidget { background-color: #F2F2F7; font-family: '微软雅黑'; }")
        main_layout = QHBoxLayout(self); main_layout.setSpacing(15); main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.addWidget(self._create_left_panel(), 1)
        main_layout.addWidget(self._create_right_panel(), 3)

    def _create_left_panel(self) -> QWidget:
        panel = QWidget(); panel.setStyleSheet("background-color: #FFFFFF; border-radius: 10px;")
        layout = QVBoxLayout(panel); title = QLabel("会话列表"); title.setFont(QFont("微软雅黑", 14, QFont.Bold)); title.setAlignment(Qt.AlignCenter)
        self._session_list_widget = QListWidget(); self._session_list_widget.setStyleSheet("QListWidget { border: none; font-size: 13px; } QListWidget::item { padding: 10px; } QListWidget::item:selected { background-color: #007AFF; color: white; border-radius: 5px; }")
        self._session_list_widget.itemClicked.connect(self._on_session_selected)
        layout.addWidget(title); layout.addWidget(self._session_list_widget)
        return panel

    def _create_right_panel(self) -> QWidget:
        panel = QWidget(); panel.setStyleSheet("background-color: #FFFFFF; border-radius: 10px;")
        layout = QVBoxLayout(panel); layout.setContentsMargins(20, 15, 20, 20)
        top_layout = QHBoxLayout(); self._right_panel_title = QLabel("实时语音转写"); self._right_panel_title.setFont(QFont("微软雅黑", 16, QFont.Bold))
        self._export_btn = ExportButton(); self._export_btn.clicked.connect(self._export_conversation); self._export_btn.setEnabled(False)
        top_layout.addWidget(self._right_panel_title); top_layout.addStretch(1); top_layout.addWidget(self._export_btn)
        self._waveform_widget = pg.PlotWidget(); self._waveform_widget.setBackground('#FFFFFF'); self._waveform_widget.getPlotItem().hideAxis('left'); self._waveform_widget.getPlotItem().hideAxis('bottom'); self._waveform_widget.setYRange(-1, 1); self._waveform_widget.setFixedHeight(80)
        self._waveform_line = self._waveform_widget.plot(np.zeros(WAVEFORM_BUFFER_SIZE), pen=pg.mkPen('#007AFF', width=1.5)); self._recorder.set_waveform_callback(self._update_waveform)
        self._chat_display = ChatDisplay()
        self._status_label = QLabel("准备就绪"); self._status_label.setAlignment(Qt.AlignCenter)
        btn_layout = QHBoxLayout(); btn_layout.addStretch(1)
        self._start_btn = ModernButton("创建新会话", True); self._start_btn.clicked.connect(self._start_recognition)
        self._stop_btn = ModernButton("停止录音", False); self._stop_btn.clicked.connect(self._stop_recognition); self._stop_btn.setEnabled(False)
        btn_layout.addWidget(self._start_btn); btn_layout.addSpacing(15); btn_layout.addWidget(self._stop_btn); btn_layout.addStretch(1)
        layout.addLayout(top_layout); layout.addWidget(self._waveform_widget); layout.addWidget(self._chat_display, 1); layout.addWidget(self._status_label); layout.addLayout(btn_layout)
        return panel

    def _update_waveform(self, data: np.ndarray) -> None: self._waveform_line.setData(data)
    def _connect_signals(self) -> None:
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)

    def _setup_client(self) -> None:
        """初始化讯飞客户端，使用 APP_ID 和 API_KEY 生成签名"""
        try:
            if not all([APP_ID, API_KEY]): raise ValueError("请在 .env 文件中配置 APP_ID 和 API_KEY")
            
            # --- 恢复您原始代码中的签名逻辑 ---
            ts = str(int(time.time()))
            base_string = APP_ID + ts
            md5_str = hashlib.md5(base_string.encode('utf-8')).hexdigest()
            hmac_code = hmac.new(API_KEY.encode('utf-8'), md5_str.encode('utf-8'), hashlib.sha1).digest()
            sign = base64.b64encode(hmac_code).decode('utf-8')
            # -----------------------------------

            self._listener = AsrListener(self._signals)
            self._client = RtasrClient(
                app_id=APP_ID, api_key=API_KEY,
                signa=sign, ts=ts, # 传递签名和时间戳
                role_type=2, pd="medical", vad_eos=1500, lang="cn"
            )
            self._client.callback = self._listener
            self._update_status("讯飞客户端初始化完成")
        except Exception as e:
            self._update_status(f"客户端初始化失败: {str(e)}")
            self._start_btn.setEnabled(False)

    def _load_sessions(self):
        self._session_list_widget.clear(); os.makedirs(SESSION_DIR, exist_ok=True)
        for filename in sorted([f for f in os.listdir(SESSION_DIR) if f.endswith('.json')], reverse=True):
            try:
                item = QListWidgetItem(datetime.datetime.strptime(filename.replace('session_', '').replace('.json', ''), '%Y%m%d_%H%M%S').strftime('%Y-%m-%d %H:%M:%S'))
                item.setData(Qt.UserRole, os.path.join(SESSION_DIR, filename)); self._session_list_widget.addItem(item)
            except ValueError: continue

    def _on_session_selected(self, item: QListWidgetItem):
        if self._recorder.is_recording(): self._status_label.setText("请先停止当前录音"); self._session_list_widget.setCurrentRow(0); return
        if file_path := item.data(Qt.UserRole): self._display_session(file_path)

    def _display_session(self, file_path: str):
        try:
            with open(file_path, 'r', encoding='utf-8') as f: session_data = json.load(f)
            self._chat_display.clear(); [self._chat_display.add_message(text, role_id) for _, role_id, text in session_data.get("records", [])]
            self._right_panel_title.setText(f"历史会话: {datetime.datetime.fromisoformat(session_data['start_time']).strftime('%H:%M')}")
            self._is_viewing_history = True; self._start_btn.setEnabled(True); self._stop_btn.setEnabled(False); self._export_btn.setEnabled(True)
        except Exception as e: self._status_label.setText(f"加载会话失败: {e}")

    def _save_current_session(self):
        if not self._conversation_records or not self._current_session_start_time: return
        filename = f"session_{self._current_session_start_time.strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(os.path.join(SESSION_DIR, filename), 'w', encoding='utf-8') as f: json.dump({"start_time": self._current_session_start_time.isoformat(), "records": self._conversation_records}, f, ensure_ascii=False, indent=2)
        except Exception as e: self._status_label.setText(f"保存会话失败: {e}")
        finally: self._load_sessions()

    def _start_recognition(self):
        if not self._client: return
        self._is_viewing_history=False; self._chat_display.clear(); self._conversation_records.clear(); self._current_session_start_time=datetime.datetime.now()
        item = QListWidgetItem("▶️ 正在录音..."); item.setForeground(Qt.red); self._session_list_widget.insertItem(0, item); self._session_list_widget.setCurrentRow(0)
        self._right_panel_title.setText("实时语音转写")
        if (success := self._recorder.start(self._client, self._listener))[0]: self._start_btn.setEnabled(False); self._stop_btn.setEnabled(True); self._export_btn.setEnabled(False); self._status_label.setText(success[1])
        else: self._status_label.setText(success[1]); self._load_sessions()

    def _stop_recognition(self):
        self._recorder.stop(); self._start_btn.setEnabled(True); self._stop_btn.setEnabled(False); self._status_label.setText("已停止")
        self._save_current_session()
        if len(self._conversation_records) > 2: self._export_btn.setEnabled(True)

    def _on_recognition_start(self, _): self._chat_display.add_system_message("连接成功...")
    def _on_result_change(self, text, role_id): self._chat_display.update_temp_message(text, role_id)
    def _on_sentence_end(self, text, role_id): self._chat_display.complete_temp_message(text)
    def _on_recognition_complete(self, _): self._status_label.setText("识别完成"); self._stop_recognition()
    def _on_recognition_error(self, resp): self._status_label.setText(f"识别失败: {resp.get('message', '未知')}"); self._stop_recognition()
    def _update_status(self, msg): self._status_label.setText(msg)
    def _add_conversation_record(self, text, role_id, ts): self._conversation_records.append((ts, role_id, text))
    
    def _export_conversation(self):
        records, filename = [], f"医患对话_{datetime.datetime.now().strftime('%Y%m%d')}.txt"
        if self._is_viewing_history and self._session_list_widget.currentItem():
            path = self._session_list_widget.currentItem().data(Qt.UserRole)
            with open(path, 'r', encoding='utf-8') as f: records = json.load(f).get("records", [])
            filename = f"{os.path.basename(path).replace('.json', '')}.txt"
        else: records = self._conversation_records
        if not records: self._chat_display.add_system_message("无记录可导出"); return
        if not (save_path := QFileDialog.getSaveFileName(self, "导出会话", filename, "Text Files (*.txt)")[0]): return
        try:
            with open(save_path, 'w', encoding='utf-8') as f: [f.write(f"[{ts}] {'系统' if r_id == 0 else f'说话人{r_id}'}：{txt}\n") for ts, r_id, txt in records]
            self._chat_display.add_system_message(f"已导出至：\n{save_path}")
        except Exception as e: self._chat_display.add_system_message(f"导出失败：{e}")

    def closeEvent(self, event):
        if self._recorder.is_recording(): self._stop_recognition()
        event.accept()

def main() -> None:
    # 仅检查 APP_ID 和 API_KEY
    if not all([APP_ID, API_KEY]):
        print("="*60)
        print("错误：启动失败！缺少讯飞API配置信息。")
        print("请在程序目录下创建一个名为 .env 的文件，并填入以下内容：")
        print("APP_ID=您的AppID")
        print("API_KEY=您的APIKey")
        if not os.path.exists('.env'):
            with open('.env', 'w', encoding='utf-8') as f:
                f.write("APP_ID=\nAPI_KEY=\n")
            print("\n已为您自动创建一个 .env 模板文件，请填写后再重新运行。")
        print("="*60)
        sys.exit(1)

    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()