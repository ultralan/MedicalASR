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
import pyudev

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
    QListWidgetItem,
    QComboBox
)
from PyQt5.QtCore import (
    pyqtSignal,
    QObject,
    Qt,
    QSize,
    QThread,
    QTimer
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
RECORDING_COOLDOWN = 2000  # 录音开始后的冷却时间，单位毫秒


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


# USB设备监控类
class USBDeviceMonitor(QObject):
    """监控USB设备连接状态并发送信号"""
    devices_updated = pyqtSignal(list)  # 发送更新的USB设备列表
    
    def __init__(self):
        super().__init__()
        self.running = False
        self.thread = None
        self.devices = []
        
    def start_monitoring(self):
        """开始监控USB设备"""
        self.running = True
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        # 立即获取一次设备列表
        self._update_devices()
        
    def stop_monitoring(self):
        """停止监控USB设备"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join()
    
    def _monitor_loop(self):
        """监控循环，定期检查USB设备变化"""
        while self.running:
            self._update_devices()
            time.sleep(2)  # 每2秒检查一次
    
    def _update_devices(self):
        """更新USB设备列表"""
        try:
            new_devices = []
            new_devices = self._get_linux_usb_devices()
            # 只在设备列表变化时发送信号
            if new_devices != self.devices:
                self.devices = new_devices
                self.devices_updated.emit(new_devices)
        except Exception as e:
            print(f"USB设备更新失败: {e}")
    
    def _get_linux_usb_devices(self):
        """获取Linux系统的USB存储设备"""
        devices = []
        try:
            context = pyudev.Context()
            for device in context.list_devices(subsystem='block', ID_BUS='usb'):
                if device.get('DEVTYPE') == 'disk':
                    mount_point = self._get_linux_mount_point(device.device_node)
                    if mount_point:
                        devices.append({
                            "name": f"{device.get('ID_FS_LABEL', 'USB设备')} ({device.device_node})",
                            "path": mount_point
                        })
        except Exception as e:
            print(f"Linux USB设备获取失败: {e}")
        return devices
    
    def _get_linux_mount_point(self, device_node):
        """获取Linux设备的挂载点"""
        try:
            with open('/proc/mounts', 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts[0] == device_node:
                        return parts[1]
            # 检查分区
            with open('/proc/mounts', 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts[0].startswith(device_node):
                        return parts[1]
        except Exception as e:
            print(f"获取挂载点失败: {e}")
        return None


# --- SignalEmitter, AsrListener, AudioRecorder 等类 ---
class SignalEmitter(QObject):
    start_signal = pyqtSignal(dict); begin_signal = pyqtSignal(dict); change_signal = pyqtSignal(str, int)
    end_signal = pyqtSignal(str, int); complete_signal = pyqtSignal(dict); error_signal = pyqtSignal(dict)
    status_signal = pyqtSignal(str); new_message_signal = pyqtSignal(str, int, str)
    # 新增信号用于线程安全地更新UI
    update_ui_signal = pyqtSignal()
    # 新增线程状态信号
    thread_state_signal = pyqtSignal(bool)

class AsrListener(RtasrCallback):
    def __init__(self, signals: SignalEmitter) -> None:
        super().__init__(); self._signals = signals; self._cache: Dict[int, Tuple[str, int]] = {}
        self._current_idx: int = -1; self._current_role: int = 1; self._segment_ended: Dict[int, bool] = {}
    def chunk(self, chunk: str, **kwargs) -> None:
        try:
            # 修复：检查chunk是否为空或无效
            if not chunk or not isinstance(chunk, str):
                print("收到空的或无效的识别结果")
                return
                
            # 尝试解析JSON，增加错误处理
            try:
                data = json.loads(chunk)
            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {e}，原始数据: {chunk[:100]}")  # 只显示前100个字符
                return
                
            if "code" in data and data["code"] != 0: 
                self._signals.error_signal.emit(data); 
                return
                
            if "ls" in data and data["ls"] is True:
                self._signals.start_signal.emit(data); self._cache.clear(); self._current_idx = -1
                self._segment_ended.clear(); self._current_role = 1
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._signals.new_message_signal.emit("=== 会话开始 ===", 0, start_time)
                return
                
            if "cn" in data and "st" in data["cn"]:
                cn_data = data["cn"]; result_type = cn_data["st"]["type"]; seg_id = data.get("seg_id", self._current_idx + 1)
                full_text = ""; role_ids = []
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
                if result_type == "1": 
                    self._signals.change_signal.emit(full_text, current_role)
                elif result_type == "0" and not self._segment_ended[seg_id]:
                    self._signals.end_signal.emit(full_text, current_role); 
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id; self._segment_ended[seg_id] = True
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
        self._result_thread: Optional[threading.Thread] = None
        self._waveform_data: np.ndarray = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._data_callback: Optional[Callable[[np.ndarray], None]] = None
        self._generator: Optional[Generator] = None
        self._last_send_time: float = 0.0
        self._lock = threading.RLock()  # 使用可重入锁，允许同一线程多次获取
        self._stop_event = threading.Event()  # 用于线程间通信的事件
        self._stream_closed = False  # 跟踪音频流是否已关闭
        # 新增原子布尔值用于线程间安全通信
        self._stream_valid = False

    def set_waveform_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self._data_callback = callback

    def start(self, client: RtasrClient, listener: AsrListener) -> Tuple[bool, str]:
        with self._lock:
            if self._is_recording:
                return False, "已经在录音中"
                
            try:
                # 重置状态变量
                self._stop_event.clear()
                self._stream_closed = False
                self._stream_valid = False  # 初始化为无效
                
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
                
                # 标记流为有效
                self._stream_valid = True
                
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
                self._cleanup_resources()  # 发生错误时清理资源
                return False, f"录音启动失败: {e}"

    def _record_loop(self) -> None:
        try:
            while not self._stop_event.is_set() and self._is_recording:
                # 检查流是否有效
                if not self._stream_valid or self._stream_closed:
                    break
                    
                try:
                    # 检查流是否仍然有效
                    if not self._stream or self._stream.is_stopped():
                        break
                        
                    # 使用非阻塞方式读取数据，避免线程阻塞
                    data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    audio_data = np.frombuffer(data, dtype=np.int16)
                    normalized = audio_data.astype(np.float32) / 32768.0
                    
                    shift_size = len(normalized)
                    self._waveform_data[:-shift_size] = self._waveform_data[shift_size:]
                    self._waveform_data[-shift_size:] = normalized
                    
                    if self._data_callback:
                        self._data_callback(self._waveform_data.copy())
                        
                    # 检查是否需要停止
                    if self._stop_event.wait(AUDIO_SEND_INTERVAL):
                        break
                except Exception as e:
                    print(f"录音循环错误: {e}")
                    # 检查是否是流已关闭的预期错误
                    if "Invalid stream pointer" in str(e) or not self._stream_valid:
                        break
                    if self._stop_event.is_set() or not self._is_recording or self._stream_closed:
                        break
        except Exception:
            traceback.print_exc()
        finally:
            print("录音循环已结束")

    def _process_results(self) -> None:
        if not self._generator or not self._listener:
            return
            
        try:
            for result in self._generator:
                # 检查是否需要停止处理结果
                if self._stop_event.is_set() or not self._is_recording or not self._stream_valid:
                    break
                if result:
                    self._listener.chunk(result)
        except Exception as e:
            # 忽略停止过程中可能出现的异常
            if not self._stop_event.is_set() and self._stream_valid:
                traceback.print_exc()
            else:
                print(f"停止过程中捕获异常: {e}")
        finally:
            print("结果处理循环已结束")

    def stop(self) -> None:
        """优化的停止录音方法，整合调试工具中的完善实现"""
        with self._lock:
            if not self._is_recording or self._stop_event.is_set() or self._stream_closed:
                print("⏹️ 没有在录音中或已停止")
                return
                
            print("\n正在停止录音...")
            
            # 首先设置停止事件，通知所有线程
            self._stop_event.set()
            # 立即标记流为无效
            self._stream_valid = False
            
            # 先停止结果处理线程
            if self._result_thread and self._result_thread.is_alive():
                try:
                    # 等待结果线程结束
                    self._result_thread.join(timeout=2.0)
                except Exception as e:
                    print(f"等待结果线程结束错误: {e}")

            # 安全关闭音频流
            self._close_audio_stream()
            
            # 发送结束信号前检查客户端是否仍然有效
            try:
                if self._client and hasattr(self._client, 'send') and not self._stream_closed:
                    end_signal = json.dumps({"end": True}).encode('utf-8')
                    self._client.send(end_signal)
            except Exception as e:
                print(f"发送结束信号失败: {e}")

        # 等待录音线程结束
        if self._thread and self._thread.is_alive():
            try:
                self._thread.join(timeout=2.0)
            except Exception as e:
                print(f"等待录音线程结束错误: {e}")

        # 清理音频资源
        self._cleanup_resources()
        
        with self._lock:
            self._is_recording = False
            print("录音已停止，资源已清理")

    def _close_audio_stream(self) -> None:
        """专门用于关闭音频流的方法，设置流关闭标志"""
        if self._stream and not self._stream_closed:
            try:
                if not self._stream.is_stopped():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception as e:
                print(f"关闭音频流错误: {e}")
            finally:
                self._stream_closed = True  # 标记流已关闭
                self._stream_valid = False  # 标记流无效
                self._stream = None

    def _cleanup_resources(self) -> None:
        """安全清理音频资源"""
        try:
            # 先清理客户端相关资源
            self._client = None
            self._listener = None
            self._generator = None

            # 确保音频流已关闭
            self._close_audio_stream()

            if self._pyaudio:
                try:
                    self._pyaudio.terminate()
                except Exception as e:
                    print(f"终止PyAudio错误: {e}")
                self._pyaudio = None
        except Exception as e:
            print(f"清理资源错误: {e}")


# --- UI 组件类 ---
class ModernButton(QPushButton):
    def __init__(self, text: str, primary: bool = True, icon: Optional[QIcon] = None) -> None:
        super().__init__(text)
        if icon: self.setIcon(icon); self.setIconSize(QSize(16, 16))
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
        super().__init__(); self._text = text; self._role_id = role_id; self._is_temporary = is_temporary; self._setup_ui()
    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self); layout.setContentsMargins(10, 5, 10, 5)
        if self._role_id == 1: layout.addStretch(1)
        bubble = QLabel(f"（说话人{self._role_id}）{self._text}"); bubble.setWordWrap(True); bubble.setTextInteractionFlags(Qt.TextSelectableByMouse); bubble.setFont(QFont("微软雅黑", 11))
        if self._role_id == 1: bubble.setStyleSheet(f"background-color: {'#C7C7CC' if self._is_temporary else '#007AFF'}; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        elif self._role_id >= 2: bubble.setStyleSheet(f"background-color: {'#C7CCCA' if self._is_temporary else '#34C759'}; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        else: bubble.setStyleSheet("background-color: #F2F2F7; color: #8E8E93; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        layout.addWidget(bubble)
        if self._role_id != 1: layout.addStretch(1)
    def update_text(self, text: str):
        self._text = text
        if bubble := self.findChild(QLabel): bubble.setText(f"（说话人{self._role_id}）{text}")
    def set_complete(self):
        if self._is_temporary: self._is_temporary = False; self._setup_ui()

class ChatDisplay(QScrollArea):
    def __init__(self) -> None:
        super().__init__(); self._current_temp_bubble: Optional[ChatBubble] = None; self._current_role_id: int = 1; self._setup_ui()
    def _setup_ui(self) -> None:
        self.setWidgetResizable(True); self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._container = QWidget(); self._layout = QVBoxLayout(self._container); self._layout.setSpacing(5); self._layout.setContentsMargins(10, 10, 10, 10)
        self._layout.addStretch(1); self.setWidget(self._container)
        self.setStyleSheet("""QScrollArea { background-color: white; border: 1px solid #E5E5EA; border-radius: 10px; } QScrollBar:vertical { background-color: #F2F2F7; width: 8px; border-radius: 4px; } QScrollBar::handle:vertical { background-color: #C7C7CC; border-radius: 4px; min-height: 20px; } QScrollBar::handle:vertical:hover { background-color: #AEAEB2; }""")
    def clear(self) -> None:
        if self._current_temp_bubble: self._current_temp_bubble.deleteLater(); self._current_temp_bubble = None
        while self._layout.count() > 1:
            if item := self._layout.takeAt(0):
                if widget := item.widget(): widget.deleteLater()
    def add_message(self, text: str, role_id: int, is_temp: bool = False) -> None:
        if text.strip(): bubble = ChatBubble(text.strip(), role_id, is_temporary=is_temp); self._layout.insertWidget(self._layout.count() - 1, bubble); self._auto_scroll()
    def update_temp_message(self, text: str, role_id: int):
        if not text.strip(): return
        if self._current_temp_bubble is not None and self._current_role_id != role_id: self.complete_temp_message(self._current_temp_bubble._text)
        if self._current_temp_bubble is None or self._current_role_id != role_id:
            self._current_role_id = role_id; self._current_temp_bubble = ChatBubble(text.strip(), role_id, True); self._layout.insertWidget(self._layout.count() - 1, self._current_temp_bubble)
        else: self._current_temp_bubble.update_text(text.strip())
        self._auto_scroll()
    def complete_temp_message(self, final_text: str):
        if self._current_temp_bubble is not None:
            if final_text.strip():
                if final_text[-1] not in '。，,.;；？！': final_text += '。'
                self._current_temp_bubble.update_text(final_text); self._current_temp_bubble.set_complete()
            else: self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None; self._auto_scroll()
    def add_system_message(self, text: str):
        label = QLabel(text); label.setAlignment(Qt.AlignCenter); label.setStyleSheet("color: #8E8E93; font-size: 12px; padding: 5px; background: transparent;")
        self._layout.insertWidget(self._layout.count() - 1, label); self._auto_scroll()
    def _auto_scroll(self): QApplication.processEvents(); self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


# --- 主应用窗口 ---
class SpeechRecognitionApp(QWidget):
    """主应用窗口，集成会话管理和USB设备检测"""
    def __init__(self) -> None:
        super().__init__()
        # 核心组件
        self.session_manager = SessionManager(SESSIONS_DIR)
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._signals = SignalEmitter()
        
        # 新增USB设备监控
        self._usb_monitor = USBDeviceMonitor()
        self._usb_devices = []  # 存储当前检测到的USB设备
        self._selected_usb_device = None  # 当前选中的USB设备
        
        # 状态变量
        self._current_session_id: Optional[str] = None
        self._is_processing_stop = False  # 防止重复调用停止操作
        self._recording_cooldown = False  # 录音冷却状态
        self._cooldown_timer = QTimer(self)  # 冷却计时器
        self._is_recording = False  # 新增：跟踪当前录音状态
        
        self._init_ui()
        self._connect_signals()
        self._setup_waveform()
        
        # 启动时加载会话列表和USB监控
        self._populate_session_list()
        self._usb_monitor.start_monitoring()

    def _init_ui(self) -> None:
        self.setWindowTitle("门诊诊医患对话数据采集")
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

        # 顶部布局 - 添加USB设备选择框
        top_layout = QHBoxLayout()
        title = QLabel("门诊医患对话数据采集"); title.setStyleSheet("font-size: 20px; font-weight: 600; color: #1D1D1F;")
        top_layout.addWidget(title); top_layout.addStretch(1)
        
        # 新增：USB设备选择下拉框
        self._usb_combo = QComboBox()
        self._usb_combo.setStyleSheet("""QComboBox { border: 1px solid #E5E5EA; border-radius: 8px; padding: 6px; min-width: 150px; }
                                        QComboBox::drop-down { border-left: 1px solid #E5E5EA; }""")
        self._usb_combo.setToolTip("选择要导出到的USB设备")
        self._usb_combo.hide()  # 初始隐藏
        top_layout.addWidget(self._usb_combo)
        top_layout.addSpacing(10)
        
        self._export_btn = ExportButton("导出 TXT"); self._export_btn.setEnabled(False)
        top_layout.addWidget(self._export_btn)
        right_layout.addLayout(top_layout)
        
        self._waveform_widget = pg.PlotWidget(); right_layout.addWidget(self._waveform_widget)
        self._chat_display = ChatDisplay(); right_layout.addWidget(self._chat_display)
        self._status_label = QLabel("请从左侧选择或新建一个会话"); self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("color: #8E8E93; font-size: 12px;"); right_layout.addWidget(self._status_label)
        
        btn_layout = QHBoxLayout(); btn_layout.addStretch(1)
        self._start_btn = ModernButton("开始录音", primary=True); self._start_btn.setEnabled(False)
        self._stop_btn = ModernButton("停止录音", primary=False); self._stop_btn.setEnabled(False)
        btn_layout.addWidget(self._start_btn); btn_layout.addSpacing(15); btn_layout.addWidget(self._stop_btn)
        btn_layout.addStretch(1); right_layout.addLayout(btn_layout)
        
        # --- 组合UI ---
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([250, 750])
        main_layout.addWidget(splitter)

    def _setup_waveform(self):
        self._waveform_widget.setBackground('#FFFFFF'); self._waveform_widget.setYRange(-1, 1); self._waveform_widget.setFixedHeight(80)
        plot_item = self._waveform_widget.getPlotItem(); plot_item.hideAxis('left'); plot_item.hideAxis('bottom'); plot_item.hideButtons(); plot_item.setMenuEnabled(False)
        self._waveform_widget.setMouseEnabled(x=False, y=False); self._waveform_widget.setStyleSheet("border: 1px solid #E5E5EA; border-radius: 8px;")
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
        self._signals.update_ui_signal.connect(self._update_ui)  # 连接UI更新信号
        self._signals.thread_state_signal.connect(self._on_thread_state_change)
        
        # 会话管理UI信号
        self._new_session_btn.clicked.connect(self._create_new_session)
        self._delete_session_btn.clicked.connect(self._delete_selected_session)
        self._session_list_widget.currentItemChanged.connect(self._on_session_selection_changed)

        # 核心功能按钮信号
        self._start_btn.clicked.connect(self._start_recognition)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._export_btn.clicked.connect(self._export_conversation)
        
        # 新增：USB设备相关信号
        self._usb_monitor.devices_updated.connect(self._on_usb_devices_updated)
        self._usb_combo.currentIndexChanged.connect(self._on_usb_device_selected)
        
        # 冷却计时器信号
        self._cooldown_timer.timeout.connect(self._end_recording_cooldown)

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
        # 如果处于录音冷却期，不允许创建新会话
        if self._recording_cooldown:
            QMessageBox.information(self, "操作限制", "录音开始后5秒内不允许创建新会话")
            return
            
        new_session = self.session_manager.create_session()
        self._populate_session_list()
        for i in range(self._session_list_widget.count()):
            item = self._session_list_widget.item(i)
            if item.data(Qt.UserRole) == new_session['session_id']:
                self._session_list_widget.setCurrentItem(item)
                break
    
    def _delete_selected_session(self) -> None:
        """处理删除会话按钮点击"""
        # 如果处于录音冷却期，不允许删除会话
        if self._recording_cooldown:
            QMessageBox.information(self, "操作限制", "录音开始后5秒内不允许删除会话")
            return
            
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
        # 如果处于录音冷却期，不允许切换会话
        if self._recording_cooldown:
            QMessageBox.information(self, "操作限制", "录音开始后5秒内不允许切换会话")
            # 恢复之前的选择
            if hasattr(self, '_last_selected_item') and self._last_selected_item:
                self._session_list_widget.setCurrentItem(self._last_selected_item)
            return
            
        # 保存当前选择，用于冷却期恢复
        self._last_selected_item = current_item
        
        if self._is_recording:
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
                    try: role_id = int(role_text.replace("说话人", ""))
                    except: pass
                
                if "===" in record.get("text", ""):
                     self._chat_display.add_system_message(f"[{record.get('timestamp')}] {record.get('text')}")
                else:
                    self._chat_display.add_message(record.get("text", ""), role_id)
        
        self._update_control_buttons_state()
        self._status_label.setText(f"已加载会话: {session_id}")

    def _update_control_buttons_state(self) -> None:
        """根据当前状态更新右侧按钮的可用性"""
        # 确保在主线程中更新UI
        if QThread.currentThread() != self.thread():
            self._signals.update_ui_signal.emit()
            return
            
        is_session_selected = self._current_session_id is not None

        # 冷却期间禁用相关按钮
        if self._recording_cooldown:
            self._start_btn.setEnabled(False)
            self._stop_btn.setEnabled(False)
            self._export_btn.setEnabled(False)
            self._delete_session_btn.setEnabled(False)
            self._new_session_btn.setEnabled(False)
            self._usb_combo.setEnabled(False)
        else:
            # 使用显式的_is_recording状态来控制按钮
            self._start_btn.setEnabled(is_session_selected and not self._is_recording and not self._is_processing_stop)
            self._stop_btn.setEnabled(is_session_selected and self._is_recording and not self._is_processing_stop)
            
            # 导出按钮只有在有会话且有选中的USB设备时才可用
            self._export_btn.setEnabled(
                is_session_selected and 
                not self._is_recording and 
                self._selected_usb_device is not None
            )
            
            self._delete_session_btn.setEnabled(is_session_selected and not self._is_recording)
            self._new_session_btn.setEnabled(not self._is_recording)
            self._usb_combo.setEnabled(not self._is_recording)

    def _update_ui(self) -> None:
        """在主线程中更新UI状态"""
        self._update_control_buttons_state()

    def _on_thread_state_change(self, is_running: bool) -> None:
        """处理线程状态变化"""
        self._update_control_buttons_state()

    def _initialize_session(self) -> bool:
        try:
            if not APP_ID or not API_KEY:
                raise ValueError(".env 文件中 APP_ID 或 API_KEY 未配置")
                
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
        
        success, message = self._recorder.start(self._client, self._listener)
        if success:
            self._is_recording = True  # 更新录音状态
            self._stop_btn.setEnabled(True)
            # 启动冷却计时器
            self._start_recording_cooldown()
            self._update_control_buttons_state()
            self._update_status(message)
        else:
            self._update_status(message)

    def _start_recording_cooldown(self) -> None:
        """启动录音冷却期"""
        self._recording_cooldown = True
        self._cooldown_timer.start(RECORDING_COOLDOWN)  # 2秒后触发超时
        self._update_control_buttons_state()
        
    def _end_recording_cooldown(self) -> None:
        """结束录音冷却期"""
        self._recording_cooldown = False
        self._cooldown_timer.stop()
        self._update_status("录音已就绪，可以停止")
        self._update_control_buttons_state()

    def _stop_recognition(self) -> None:
        # 如果处于录音冷却期，不允许停止录音
        if self._recording_cooldown:
            QMessageBox.information(self, "操作限制", "录音开始后5秒内不允许停止录音")
            return
            
        # 防止重复调用停止操作
        if self._is_processing_stop:
            return
            
        self._is_processing_stop = True
        self._stop_btn.setEnabled(False)  # 立即禁用停止按钮
        self._start_btn.setEnabled(False)  # 防止在停止过程中再次开始
        
        # 使用QTimer在主线程中延迟处理，避免UI阻塞
        QTimer.singleShot(0, self._perform_stop)

    def _perform_stop(self) -> None:
        """实际执行停止操作的方法"""
        try:
            # 停止录音 - 调用优化后的stop()方法
            self._recorder.stop()
            
            # 重置当前的临时气泡
            self._chat_display.complete_temp_message("")
            
            # 重置客户端和监听器
            self._client = None
            self._listener = None
            
            # 更新状态
            self._signals.status_signal.emit("已停止录音，可以重新开始")
            
        except Exception as e:
            print(f"停止录音错误: {e}")
            self._signals.status_signal.emit(f"停止录音时出错: {e}")
        finally:
            # 恢复状态并更新UI
            self._is_recording = False  # 确保录音状态被重置
            self._is_processing_stop = False
            self._signals.update_ui_signal.emit()  # 触发UI更新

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
        """导出当前选中的会话为TXT文件到选定的USB设备"""
        if not self._current_session_id:
            QMessageBox.warning(self, "提示", "请先选择一个要导出的会话。"); return
            
        if not self._selected_usb_device:
            QMessageBox.warning(self, "提示", "请先选择一个USB设备。"); return
        
        session_data = self.session_manager.load_session(self._current_session_id)
        if not session_data or not session_data.get("records"):
            QMessageBox.information(self, "提示", "当前会话没有记录可导出。"); return

        # 使用选中的USB设备路径作为保存位置
        usb_path = self._selected_usb_device["path"]
        default_filename = f"{self._current_session_id}.txt"
        file_path = os.path.join(usb_path, default_filename)
        
        # 检查文件是否已存在
        if os.path.exists(file_path):
            reply = QMessageBox.question(
                self, "文件已存在", 
                f"文件 {default_filename} 已存在，是否覆盖？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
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

    # --- USB设备相关方法 ---
    def _on_usb_devices_updated(self, devices: list):
        """USB设备列表更新时调用"""
        self._usb_devices = devices
        
        # 在主线程中更新UI
        if QThread.currentThread() != self.thread():
            QTimer.singleShot(0, lambda: self._update_usb_combo(devices))
        else:
            self._update_usb_combo(devices)
    
    def _update_usb_combo(self, devices: list):
        """更新USB设备选择下拉框"""
        current_index = self._usb_combo.currentIndex()
        current_device_id = None
        
        # 保存当前选中的设备ID
        if current_index >= 0 and len(self._usb_devices) > 0:
            current_device_id = self._usb_combo.itemData(current_index)
        
        # 更新下拉框内容
        self._usb_combo.clear()
        
        if not devices:
            # 没有USB设备
            self._usb_combo.hide()
            self._selected_usb_device = None
        else:
            # 有USB设备，显示下拉框
            self._usb_combo.show()
            for i, device in enumerate(devices):
                self._usb_combo.addItem(device["name"], i)
            
            # 尝试恢复之前的选择
            if current_device_id is not None and 0 <= current_device_id < len(devices):
                self._usb_combo.setCurrentIndex(current_device_id)
                self._selected_usb_device = devices[current_device_id]
            else:
                # 默认选择第一个设备
                self._usb_combo.setCurrentIndex(0)
                self._selected_usb_device = devices[0]
        
        # 更新导出按钮状态
        self._update_control_buttons_state()
    
    def _on_usb_device_selected(self, index: int):
        """选择USB设备时调用"""
        if 0 <= index < len(self._usb_devices):
            self._selected_usb_device = self._usb_devices[index]
            self._update_control_buttons_state()
        else:
            self._selected_usb_device = None
            self._export_btn.setEnabled(False)

    # --- 其他信号处理方法 (UI更新) ---
    def _on_recognition_start(self, _: dict) -> None:
        self._chat_display.add_system_message("开始识别...")

    def _on_result_change(self, text: str, role_id: int) -> None:
        self._chat_display.update_temp_message(text, role_id)

    def _on_sentence_end(self, text: str, role_id: int) -> None:
        self._chat_display.complete_temp_message(text)
    
    def _on_recognition_complete(self, _: dict) -> None: 
        """当识别完成后，只停止录音，不退出程序。"""
        self._chat_display.add_system_message("识别完成")
        self._stop_recognition()
        
    def _on_recognition_error(self, response: dict) -> None:
        self._chat_display.add_system_message(f"识别失败: {response.get('message', '未知错误')}")
        self._stop_recognition()
        
    def _update_status(self, message: str) -> None:
        self._status_label.setText(message)

    def _update_waveform(self, data: np.ndarray) -> None:
        self._waveform_line.setData(data)
    
    def closeEvent(self, event) -> None: 
        if self._is_processing_stop:
            event.ignore()
            return
            
        if self._is_recording:
            self._stop_recognition()
            # 等待停止操作完成
            time.sleep(0.5)
        
        # 停止USB监控
        self._usb_monitor.stop_monitoring()
            
        event.accept()

def main() -> None:
    # 捕获所有未处理的异常
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
            
        print(f"未处理的异常: {exc_type} {exc_value}")
        traceback.print_tb(exc_traceback)
        QMessageBox.critical(None, "程序错误", f"发生未处理的异常:\n{exc_value}")
    
    sys.excepthook = handle_exception
    
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
