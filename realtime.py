import sys
import threading
import time
import json
import datetime
import socket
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
import wave
import csv
import faulthandler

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
    QScroller,
    QSplitter,
    QMessageBox,
    QListWidgetItem,
    QDialog,
    QLineEdit,
    QFormLayout,
)
from PyQt5.QtCore import (
    pyqtSignal,
    QObject,
    Qt,
    QSize,
    QThread,
    QTimer,
)
from PyQt5.QtGui import QFont, QIcon

import numpy as np
import pyaudio
import pyqtgraph as pg

from xfyunsdkspeech.rtasr_client import RtasrClient, RtasrCallback
from dotenv import load_dotenv
import subprocess

from server_module import ServerThread, PORT as SERVER_PORT

faulthandler.enable()

load_dotenv()

APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')
SESSIONS_DIR = "sessions" 
DEFAULT_LOCAL_EXPORT_DIR = os.path.expanduser("records")
VOICEPRINT_DIR = "voiceprints"  # 声纹文件存储目录

# 识别音频参数
CHUNK_SIZE = 1280
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000 
WAVEFORM_BUFFER_SIZE = 2048
AUDIO_SEND_INTERVAL = 0.04
UPLOAD_TIMEOUT = 15.0
SILENCE_TIMEOUT = 3000  # 静音超时时间

# 声纹录制参数
VOICEPRINT_SAMPLE_RATE = 16000
VOICEPRINT_CHANNELS = 1
VOICEPRINT_CHUNK = 1024
VOICEPRINT_MAX_DURATION = 30  # 最长录制时长

# 导出音频参数
EXPORT_SAMPLE_RATE = 44100 
EXPORT_CHANNELS = 2
EXPORT_FORMAT = pyaudio.paInt32
EXPORT_CHUNK_SIZE = 2048 


# 医生声纹录制对话框
class DoctorVoiceprintDialog(QDialog):
    """医生声纹录制对话框"""
    
    # 信号定义
    recording_started = pyqtSignal()
    recording_stopped = pyqtSignal()
    voiceprint_saved = pyqtSignal(str)  # 发送保存的文件路径
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("录制医生声纹")
        self.setFixedSize(500, 400)
        self.setModal(True)
        
        # 录音相关变量
        self._is_recording = False
        self._audio = None
        self._stream = None
        self._frames = []  # 存储录音帧
        self._recording_thread = None
        self._recording_time = 0
        self._voiceprint_path = os.path.join(VOICEPRINT_DIR, "doctor_voiceprint.wav")
        
        # 确保声纹目录存在
        if not os.path.exists(VOICEPRINT_DIR):
            os.makedirs(VOICEPRINT_DIR)
        
        # 波形显示数据
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        
        self._init_ui()
        self._connect_signals()
        
        # 计时器用于更新录音时间
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_recording_time)
        
        # 检查是否已有声纹文件
        self._check_existing_voiceprint()
    
    def _init_ui(self):
        """初始化UI界面"""
        layout = QVBoxLayout(self)
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        
        # 标题和说明
        title_label = QLabel("录制医生声纹")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #1D1D1F;")
        layout.addWidget(title_label)
        
        desc_label = QLabel("请录制医生的声音样本（建议5-10秒），用于后续对话中的角色识别")
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setStyleSheet("font-size: 13px; color: #666666; padding: 5px;")
        layout.addWidget(desc_label)
        
        # 波形显示区域
        self._waveform_widget = pg.PlotWidget()
        self._waveform_widget.setBackground('#FFFFFF')
        self._waveform_widget.setYRange(-1, 1)
        self._waveform_widget.setFixedHeight(100)
        plot_item = self._waveform_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)
        self._waveform_widget.setMouseEnabled(x=False, y=False)
        self._waveform_widget.setStyleSheet("border: 1px solid #E5E5EA; border-radius: 8px;")
        self._waveform_line = self._waveform_widget.plot(self._waveform_data, pen=pg.mkPen('#007AFF', width=1.5))
        layout.addWidget(self._waveform_widget)
        
        # 录音状态显示
        self._status_label = QLabel("未录音")
        self._status_label.setAlignment(Qt.AlignCenter)
        self._status_label.setStyleSheet("font-size: 14px; color: #8E8E93; padding: 10px;")
        layout.addWidget(self._status_label)
        
        # 录音时间显示
        self._time_label = QLabel("录音时长：00:00")
        self._time_label.setAlignment(Qt.AlignCenter)
        self._time_label.setStyleSheet("font-size: 13px; color: #3C3C43;")
        layout.addWidget(self._time_label)
        
        # 现有声纹信息
        self._existing_info_label = QLabel("")
        self._existing_info_label.setAlignment(Qt.AlignCenter)
        self._existing_info_label.setStyleSheet("font-size: 12px; color: #34C759;")
        layout.addWidget(self._existing_info_label)
        
        # 按钮布局
        button_layout = QHBoxLayout()
        button_layout.setSpacing(15)
        
        self._record_btn = QPushButton("开始录音")
        self._record_btn.setStyleSheet("""
            QPushButton {
                background-color: #007AFF;
                color: white;
                border: none;
                border-radius: 18px;
                padding: 12px 16px;
                font-weight: 500;
                font-size: 12px;
                min-width: 30px;
            }
            QPushButton:hover {
                background-color: #0056CC;
            }
            QPushButton:pressed {
                background-color: #004999;
            }
            QPushButton:disabled {
                background-color: #E5E5EA;
                color: #8E8E93;
            }
        """)
        
        
        self._delete_btn = QPushButton("删除声纹")
        self._delete_btn.setEnabled(False)
        self._delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #FF3B30;
                color: white;
                border: none;
                border-radius: 18px;
                padding: 12px 16px;
                font-weight: 500;
                font-size: 12px;
                min-width: 30px;
            }
            QPushButton:hover {
                background-color: #D70015;
            }
            QPushButton:pressed {
                background-color: #AC0014;
            }
            QPushButton:disabled {
                background-color: #E5E5EA;
                color: #8E8E93;
            }
        """)
        
        self._close_btn = QPushButton("关闭")
        self._close_btn.setStyleSheet("""
            QPushButton {
                background-color: #8E8E93;
                color: white;
                border: none;
                border-radius: 18px;
                padding: 12px 16px;
                font-weight: 500;
                font-size: 12px;
                min-width: 30px;
            }
            QPushButton:hover {
                background-color: #6D6D70;
            }
            QPushButton:pressed {
                background-color: #48484A;
            }
        """)
        
        button_layout.addWidget(self._record_btn)
        button_layout.addWidget(self._delete_btn)
        button_layout.addStretch()
        button_layout.addWidget(self._close_btn)
        
        layout.addLayout(button_layout)
    
    def _connect_signals(self):
        """连接信号槽"""
        self._record_btn.clicked.connect(self._toggle_recording)
        self._delete_btn.clicked.connect(self._delete_voiceprint)
        self._close_btn.clicked.connect(self.close)
    
    def _check_existing_voiceprint(self):
        """检查是否已有声纹文件"""
        if os.path.exists(self._voiceprint_path):
            file_size = os.path.getsize(self._voiceprint_path)
            file_time = datetime.datetime.fromtimestamp(os.path.getmtime(self._voiceprint_path))
            self._existing_info_label.setText(
                f"已有声纹文件 (大小: {file_size//1024}KB, 时间: {file_time.strftime('%Y-%m-%d %H:%M')})"
            )
            self._delete_btn.setEnabled(True)
        else:
            self._existing_info_label.setText("尚未录制声纹")
            self._delete_btn.setEnabled(False)
    
    def _toggle_recording(self):
        """切换录音状态"""
        if not self._is_recording:
            self._start_recording()
        else:
            self._stop_recording()
    
    def _start_recording(self):
        """开始录音"""
        try:
            self._is_recording = True
            self._frames = []  # 重置音频帧缓存
            self._recording_time = 0
            
            # 初始化PyAudio
            self._audio = pyaudio.PyAudio()
            self._stream = self._audio.open(
                format=AUDIO_FORMAT,
                channels=VOICEPRINT_CHANNELS,
                rate=VOICEPRINT_SAMPLE_RATE,
                input=True,
                frames_per_buffer=VOICEPRINT_CHUNK
            )
            
            # 更新UI
            self._record_btn.setText("停止录音")
            self._record_btn.setStyleSheet("""
                QPushButton {
                    background-color: #FF3B30;
                    color: white;
                    border: none;
                    border-radius: 22px;
                    padding: 12px 24px;
                    font-weight: 500;
                    font-size: 14px;
                    min-width: 120px;
                }
                QPushButton:hover {
                    background-color: #D70015;
                }
            """)
            self._status_label.setText("正在录音...")
            self._status_label.setStyleSheet("font-size: 14px; color: #FF3B30; padding: 10px;")
            self._delete_btn.setEnabled(False)
            self._close_btn.setEnabled(False)
            
            # 启动录音线程
            self._recording_thread = threading.Thread(target=self._record_audio, daemon=True)
            self._recording_thread.start()
            
            # 启动计时器
            self._timer.start(100)  # 每100ms更新一次
            
            self.recording_started.emit()
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"无法启动录音: {e}")
            self._reset_recording_state()
    
    def _record_audio(self):
        """录音线程函数"""
        try:
            while self._is_recording:
                data = self._stream.read(VOICEPRINT_CHUNK, exception_on_overflow=False)
                self._frames.append(data)  # 缓存音频帧
                
                # 更新波形显示
                audio_data = np.frombuffer(data, dtype=np.int16)
                normalized = audio_data.astype(np.float32) / 32768.0
                
                # 简单降采样以适应显示缓冲区
                if len(normalized) > 0:
                    # 更新波形数据
                    shift_size = min(len(normalized), WAVEFORM_BUFFER_SIZE // 4)
                    self._waveform_data[:-shift_size] = self._waveform_data[shift_size:]
                    self._waveform_data[-shift_size:] = normalized[:shift_size]
                
                # 检查最大录音时长
                if self._recording_time >= VOICEPRINT_MAX_DURATION:
                    self._is_recording = False
                    QTimer.singleShot(0, self._stop_recording)
                    break
                    
        except Exception as e:
            print(f"录音线程错误: {e}")
    
    def _stop_recording(self):
         """停止录音"""
         if not self._is_recording:
             return
             
         self._is_recording = False
         self._timer.stop()
         
         # 等待录音线程结束（使用超时和锁保护）
         with self._stream_close_lock:
             if self._recording_thread and self._recording_thread.is_alive():
                 self._recording_thread.join(timeout=self._thread_join_timeout)
                 if self._recording_thread.is_alive():
                     print("录音线程仍在运行，强制标记为非活跃")
                     self._stream_valid = False
                     
         # 关闭音频流（使用锁保护）
         with self._stream_close_lock:
             if self._stream:
                 try:
                     if not self._stream.is_stopped():
                         self._stream.stop_stream()
                     self._stream.close()
                     print("主音频流已安全关闭")
                 except Exception as e:
                     print(f"关闭流错误: {e}")
                 finally:
                     self._stream = None
             
             # 关闭VoiceprintStream的实时流
             if self._voiceprint_stream:
                 try:
                     rt_stream = self._voiceprint_stream.realtime_stream
                     if rt_stream and not rt_stream.is_stopped():
                         rt_stream.stop_stream()
                     rt_stream.close()
                     print("Voiceprint实时流已安全关闭")
                 except Exception as e:
                     print(f"关闭Voiceprint流错误: {e}")
                 finally:
                     self._voiceprint_stream = None
     
         # 保存录音
         if self._frames:
             self._save_recording()
         
         # 重置UI
         self._record_btn.setText("重新录音")
         self._record_btn.setStyleSheet("""
             QPushButton {
                 background-color: #007AFF;
                 color: white;
                 border: none;
                 border-radius: 22px;
                 padding: 12px 24px;
                 font-weight: 500;
                 font-size: 14px;
                 min-width: 120px;
             }
             QPushButton:hover {
                 background-color: #0056CC;
             }
         """)
         self._status_label.setText("录音完成")
         self._status_label.setStyleSheet("font-size: 14px; color: #34C759; padding: 10px;")
         self._close_btn.setEnabled(True)
         
         self.recording_stopped.emit()
    
    def _save_recording(self):
        """保存录音文件"""
        try:
            wf = wave.open(self._voiceprint_path, 'wb')
            wf.setnchannels(VOICEPRINT_CHANNELS)
            wf.setsampwidth(self._audio.get_sample_size(AUDIO_FORMAT))
            wf.setframerate(VOICEPRINT_SAMPLE_RATE)
            wf.writeframes(b''.join(self._frames))
            wf.close()
            
            self._check_existing_voiceprint()
            self.voiceprint_saved.emit(self._voiceprint_path)
            
            QMessageBox.information(self, "成功", f"声纹已保存至:\n{self._voiceprint_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"保存声纹失败: {e}")
    
    def _delete_voiceprint(self):
        """删除声纹文件"""
        reply = QMessageBox.question(
            self, "确认删除", 
            "确定要删除当前的医生声纹文件吗？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                if os.path.exists(self._voiceprint_path):
                    os.remove(self._voiceprint_path)
                self._check_existing_voiceprint()
                QMessageBox.information(self, "成功", "声纹文件已删除")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"删除声纹文件失败: {e}")
    
    def _update_recording_time(self):
        """更新录音时间显示和波形"""
        if self._is_recording:
            self._recording_time += 0.1
            minutes = int(self._recording_time // 60)
            seconds = int(self._recording_time % 60)
            self._time_label.setText(f"录音时长：{minutes:02d}:{seconds:02d}")
            
            # 更新波形显示
            self._waveform_line.setData(self._waveform_data)
    
    def _reset_recording_state(self):
        """重置录音状态"""
        self._is_recording = False
        self._timer.stop()
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._audio:
            self._audio.terminate()
        self._record_btn.setText("开始录音")
        self._status_label.setText("录音失败")
        self._close_btn.setEnabled(True)
    
    def closeEvent(self, event):
        """关闭窗口事件"""
        if self._is_recording:
            QMessageBox.warning(self, "提示", "请先停止录音")
            event.ignore()
        else:
            event.accept()


# 系统信息工具类
class SystemInfo:
    @staticmethod
    def get_wifi_name():
        """获取当前连接的WiFi名称（Ubuntu系统）"""
        try:
            result = subprocess.run(
                ["nmcli", "connection", "show", "--active"],
                capture_output=True,
                text=True,
                check=True
            )
            
            for line in result.stdout.split('\n'):
                if 'wifi' in line.lower():
                    parts = [p for p in line.strip().split() if p]
                    if parts:
                        return parts[0]
            
            return "未连接WiFi"
        except Exception as e:
            print(f"获取WiFi名称失败: {e}")
            return "未知WiFi"

    @staticmethod
    def get_server_info():
        """从server_info.json获取服务器信息"""
        try:
            if os.path.exists("server_info.json"):
                with open("server_info.json", "r", encoding="utf-8") as f:
                    return json.load(f)
            return {}
        except Exception as e:
            print(f"获取服务器信息失败: {e}")
            return {}

    @staticmethod
    def get_local_ip():
        """获取本机局域网IP地址"""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception as e:
            print(f"获取本地IP地址失败: {e}")
            return "127.0.0.1"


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

    def get_audio_path(self, session_id: str) -> str:
        """根据会话ID获取音频文件路径"""
        return os.path.join(self.directory, f"{session_id}_audio.wav")

    def list_sessions(self) -> List[Dict]:
        """扫描目录，返回所有会话的摘要列表"""
        sessions = []
        # 只加载最近的50个会话
        for filename in sorted(os.listdir(self.directory), reverse=True)[:50]:
            if filename.endswith(".json"):
                session_id = filename[:-5]
                session_path = self.get_session_path(session_id)
                try:
                    # 只加载基本信息，不加载完整记录
                    with open(session_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        sessions.append({
                            "session_id": data.get("session_id", session_id),
                            "created_at": data.get("created_at", "未知时间"),
                            # 不加载完整records，减少内存占用
                            "record_count": len(data.get("records", []))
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
            "records": [],
            "has_doctor_voiceprint": False  # 标记是否包含医生声纹
        }
        
        session_path = self.get_session_path(session_id)
        with open(session_path, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, ensure_ascii=False, indent=4)
        
        # 创建对应的音频文件（空文件）
        audio_path = self.get_audio_path(session_id)
        with wave.open(audio_path, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(pyaudio.get_sample_size(AUDIO_FORMAT))
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b'')
        
        print(f"创建新会话: {session_id}, 音频文件: {audio_path}")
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
        
        # 同时删除对应的音频文件
        audio_path = self.get_audio_path(session_id)
        if os.path.exists(audio_path):
            os.remove(audio_path)
            print(f"删除音频文件: {audio_path}")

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
    
    def mark_voiceprint_sent(self, session_id: str) -> None:
        """标记会话已发送医生声纹"""
        session_data = self.load_session(session_id)
        if session_data:
            session_data["has_doctor_voiceprint"] = True
            session_path = self.get_session_path(session_id)
            try:
                with open(session_path, 'w', encoding='utf-8') as f:
                    json.dump(session_data, f, ensure_ascii=False, indent=4)
            except Exception as e:
                print(f"更新会话 {session_id} 失败: {e}")
    
    def save_audio_to_session(self, session_id: str, audio_data: bytes) -> None:
        """将音频数据保存到会话的音频文件中"""
        audio_path = self.get_audio_path(session_id)
        try:
            with wave.open(audio_path, 'wb') as wf:
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(pyaudio.get_sample_size(AUDIO_FORMAT))
                wf.setframerate(SAMPLE_RATE)
                wf.writeframes(audio_data)
            print(f"音频数据已保存到: {audio_path}")
        except Exception as e:
            print(f"保存音频数据到 {session_id} 失败: {e}")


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


# 本地导出目录设置对话框
class LocalExportDirDialog(QDialog):
    """用于设置本地导出目录的对话框"""
    def __init__(self, current_dir, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置本地导出目录")
        self.setMinimumWidth(400)
        
        layout = QVBoxLayout(self)
        
        form_layout = QFormLayout()
        self.dir_edit = QLineEdit(current_dir)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self._browse_dir)
        
        form_layout.addRow("本地导出目录:", self.dir_edit)
        layout.addLayout(form_layout)
        layout.addWidget(browse_btn)
        
        # 按钮布局
        btn_layout = QHBoxLayout()
        self.ok_btn = QPushButton("确定")
        self.cancel_btn = QPushButton("取消")
        
        self.ok_btn.clicked.connect(self.accept)
        self.cancel_btn.clicked.connect(self.reject)
        
        btn_layout.addWidget(self.ok_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)
        
    def _browse_dir(self):
        dir_path = QFileDialog.getExistingDirectory(
            self, "选择导出目录", self.dir_edit.text()
        )
        if dir_path:
            self.dir_edit.setText(dir_path)
    
    def get_selected_dir(self):
        return self.dir_edit.text()


class SignalEmitter(QObject):
    start_signal = pyqtSignal(dict); begin_signal = pyqtSignal(dict); change_signal = pyqtSignal(str, int)
    end_signal = pyqtSignal(str, int); complete_signal = pyqtSignal(dict); error_signal = pyqtSignal(dict)
    status_signal = pyqtSignal(str); new_message_signal = pyqtSignal(str, int, str)
    update_ui_signal = pyqtSignal()
    # 线程状态信号
    thread_state_signal = pyqtSignal(bool)
    interim_result_signal = pyqtSignal()  
    final_result_signal = pyqtSignal()  
    server_info_updated = pyqtSignal(dict)
    
    # 中间结果显示信号（仅文本，用于居中）
    interim_display_signal = pyqtSignal(str)
    # 计时器控制信号（文本+角色ID，-1表示停止计时器）
    interim_timer_signal = pyqtSignal(str, int)
    
    # 音频数据信号
    audio_data_signal = pyqtSignal(bytes)


class AsrListener(RtasrCallback):
    def __init__(self, signals: SignalEmitter) -> None:
        super().__init__()
        self._signals = signals
        self._cache: Dict[int, Tuple[str, int]] = {}
        self._current_idx: int = -1
        self._segment_ended: Dict[int, bool] = {}
        
        # RL角色id跟踪与中间结果缓存
        self._last_valid_rl = 1  # 最后一次非0 RL（初始为医生1）
        self._last_rl_update_time = time.time()  # 最后一次RL变化时间
        self._interim_text = ""  # 中间结果文本缓存

    def chunk(self, chunk: str, **kwargs) -> None:
        try:
            if not chunk or not isinstance(chunk, str):
                print("收到空的或无效的识别结果")
                return
                
            # 解析JSON
            try:
                data = json.loads(chunk)
            except json.JSONDecodeError as e:
                print(f"JSON解析错误: {e}，原始数据: {chunk[:100]}") 
                return
                
            # 错误处理
            if "code" in data and data["code"] != 0: 
                self._signals.error_signal.emit(data)
                return
                
            # 会话开始：重置所有状态
            if "ls" in data and data["ls"] is True:
                self._signals.start_signal.emit(data)
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()
                # 重置RL和中间结果状态
                self._last_valid_rl = 1
                self._last_rl_update_time = time.time()
                self._interim_text = ""
                # 停止计时器和中间显示
                self._signals.interim_display_signal.emit("")
                self._signals.interim_timer_signal.emit("", -1)
                # 发送系统消息
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._signals.new_message_signal.emit("=== 会话开始 ===", 0, start_time)
                return
                
            # 识别结果核心处理
            if "cn" in data and "st" in data["cn"]:
                cn_data = data["cn"]
                result_type = cn_data["st"]["type"]  # 0=最终结果,1=中间结果,2=会话结束
                seg_id = data.get("seg_id", self._current_idx + 1)
                full_text = ""
                current_rls = []  # 收集当前片段的所有RL值
                
                # 初始化片段状态
                if seg_id not in self._segment_ended:
                    self._segment_ended[seg_id] = False
                
                # 提取文本和RL值
                if "rt" in cn_data["st"]:
                    for rt_item in cn_data["st"]["rt"]:
                        if "ws" in rt_item:
                            for ws_item in rt_item["ws"]:
                                if "cw" in ws_item:
                                    for cw_item in ws_item["cw"]:
                                        # 提取文本
                                        word = cw_item.get("w", "").strip()
                                        if word:
                                            full_text += word
                                        # 提取RL值（0也保留，用于判断是否有角色切换）
                                        current_rls.append(int(cw_item.get("rl", 0)))
                
                full_text = full_text.strip()
                if not full_text:
                    return
                
                # RL角色判断
                current_role = self._last_valid_rl  # 沿用最后一次有效RL
                for rl in current_rls:
                    if rl != 0:  # 非0 RL视为角色切换
                        current_role = rl
                        self._last_valid_rl = rl
                        self._last_rl_update_time = time.time()  # 更新RL变化时间
                        break  # 取第一个非0 RL作为当前角色
                
                current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                
                # 中间结果（result_type=1）：居中显示+启动计时器
                if result_type == "1":
                    self._interim_text = full_text  # 更新中间结果缓存
                    # 发送中间结果显示信号（居中）
                    self._signals.interim_display_signal.emit(full_text)
                    # 启动/重置2秒计时器（传递当前文本和角色）
                    self._signals.interim_timer_signal.emit(full_text, current_role)
                    self._signals.interim_result_signal.emit()
                
                # 最终结果（result_type=0）和会话结束（result_type=2）：直接分配角色+保存记录
                elif result_type in ("0", "2") and not self._segment_ended[seg_id]:
                    # 停止中间显示和计时器
                    self._signals.interim_display_signal.emit("")
                    self._signals.interim_timer_signal.emit("", -1)
                    # 标记片段结束
                    self._segment_ended[seg_id] = True
                    self._cache[seg_id] = (full_text, current_role)
                    self._current_idx = seg_id
                    # 发送最终结果信号
                    self._signals.end_signal.emit(full_text, current_role)
                    self._signals.new_message_signal.emit(full_text, current_role, current_time)
                    self._signals.final_result_signal.emit()
                
                # 会话结束（result_type=2）：清理状态
                if result_type == "2":
                    self._signals.interim_display_signal.emit("")
                    self._signals.interim_timer_signal.emit("", -1)
                    self._signals.complete_signal.emit(data)
                    end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self._signals.new_message_signal.emit("=== 会话结束 ===", 0, end_time)
        
        except Exception: 
            traceback.print_exc()


# 音频录制器 - 用于导出音频
class ExportAudioRecorder:
    """导出音频录制器"""
    def __init__(self, pyaudio_instance):
        self._pyaudio = pyaudio_instance
        self._stream = None
        self._is_recording = False
        self._frames = []
        self._lock = threading.Lock()
        
    def start_recording(self):
        """开始录制导出音频"""
        with self._lock:
            if self._is_recording:
                return False, "已经在录音中"
                
            try:
                self._pyaudio = pyaudio.PyAudio()
                self._stream = self._pyaudio.open(
                    format=EXPORT_FORMAT,
                    channels=EXPORT_CHANNELS,
                    rate=EXPORT_SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=EXPORT_CHUNK_SIZE
                )
                self._frames = []
                self._is_recording = True
                return True, "导出音频录制开始"
            except Exception as e:
                return False, f"导出音频录制启动失败: {str(e)}"

    def stop_recording(self):
        """停止录制导出音频"""
        with self._lock:
            if not self._is_recording:
                return b''
                
            try:
                if self._stream:
                    self._stream.stop_stream()
                    self._stream.close()
                if self._pyaudio:
                    self._pyaudio.terminate()
                    
                self._is_recording = False
                recorded_data = b''.join(self._frames)
                self._frames = []  # 清空缓存
                return recorded_data
            except Exception as e:
                print(f"停止导出音频录制错误: {e}")
                return b''
    
    def read_audio_chunk(self):
        """读取音频块"""
        if not self._is_recording or not self._stream:
            return None
            
        try:
            chunk = self._stream.read(EXPORT_CHUNK_SIZE, exception_on_overflow=False)
            with self._lock:
                if self._is_recording:
                    self._frames.append(chunk)
            return chunk
        except Exception as e:
            print(f"读取导出音频数据错误: {e}")
            return None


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
        self._lock = threading.RLock()  # 可重入锁，允许同一线程多次获取
        self._stop_event = threading.Event()  # 线程间通信的事件
        self._stream_closed = False  # 跟踪音频流是否已关闭
        self._stream_valid = False
        self._stream_closed_event = threading.Event()
        self._stream_close_lock = threading.RLock()  # 流关闭的可重入锁
        self._thread_join_timeout = 2.0  # 线程join超时时间
        self._voiceprint_sent = False  # 跟踪是否已发送声纹
        self._voiceprint_stream = None  # 声纹流
        self._frames = []  # 存储录制的音频帧
        self._signals: Optional[SignalEmitter] = None  # 添加信号发射器引用
        self._last_audio_sent_time = time.time()  # 新增：记录最后一次发送音频的时间
        self._connection_active = False  # 新增：标记连接状态
        
        self.export_recorder = ExportAudioRecorder(self._pyaudio)

    def set_waveform_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        self._data_callback = callback

    def set_signal_emitter(self, signals: SignalEmitter) -> None:
        """设置信号发射器"""
        self._signals = signals

    def get_recorded_frames(self) -> bytes:
        """返回已录制的全部 PCM 帧（用于导出时写 wav）"""
        with self._lock:
            return b''.join(self._frames)
    
    def start(self, client: RtasrClient, listener: AsrListener) -> Tuple[bool, str]:
        with self._lock:
            self._stream_closed_event.clear() # 重置事件
            self._last_audio_sent_time = time.time()  # 初始化最后发送时间
            self._connection_active = True
            if self._is_recording:
                return False, "已经在录音中"
                
            try:
                # 重置状态变量
                self._stop_event.clear()
                self._stream_closed = False
                self._stream_valid = False  
                self._voiceprint_sent = False  # 重置声纹发送标志
                self._frames = []  # 重置音频帧缓存
                
                self._client = client
                self._listener = listener
                self._is_recording = True
                self._last_send_time = time.time()
                
                # 启动导出音频录制器
                success, msg = self.export_recorder.start_recording()
                if not success:
                    print(f"导出音频录制启动失败: {msg}")
                
                # 创建声纹增强的音频流
                self._pyaudio = pyaudio.PyAudio()
                
                # 检查是否存在声纹文件
                voiceprint_path = os.path.join(VOICEPRINT_DIR, "doctor_voiceprint.wav")
                if os.path.exists(voiceprint_path):
                    # 创建组合流，先发送声纹再发送实时音频
                    self._voiceprint_stream = VoiceprintStream(voiceprint_path, self._pyaudio, 
                                                               AUDIO_FORMAT, CHANNELS, SAMPLE_RATE, CHUNK_SIZE)
                    self._stream = self._voiceprint_stream
                else:
                    # 如果没有声纹，使用普通音频流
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
                
                if self._voiceprint_stream:
                    return True, f"录音开始 - 设备: {device_name} (含医生声纹)"
                else:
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

                if self._stop_event.wait(0.01):  # 10ms检查一次
                    break
                    
                try:
                    # 检查流是否仍然有效
                    # if not self._stream or self._stream.is_stopped():
                        # break
                    # 检查超时：如果超过15秒没有发送音频且连接仍标记为活跃
                    current_time = time.time()
                    if current_time - self._last_audio_sent_time > UPLOAD_TIMEOUT and self._connection_active:
                        self._handle_timeout()  # 处理超时
                    
                    # 使用非阻塞方式读取数据，避免线程阻塞
                    data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    self._frames.append(data)  # 缓存音频帧用于导出
                    
                    # 只有实时音频才更新波形
                    if hasattr(self._stream, 'is_realtime') and self._stream.is_realtime():
                        audio_data = np.frombuffer(data, dtype=np.int16)
                        normalized = audio_data.astype(np.float32) / 32768.0
                        
                        shift_size = len(normalized)
                        self._waveform_data[:-shift_size] = self._waveform_data[shift_size:]
                        self._waveform_data[-shift_size:] = normalized
                        
                        if self._data_callback:
                            self._data_callback(self._waveform_data.copy())
                        
                    # 同步读取导出音频
                    export_chunk = self.export_recorder.read_audio_chunk()
                    if export_chunk is None:
                        print("导出音频录制已停止")

                    self._last_audio_sent_time = current_time
                    
                    # 检查是否需要停止
                    if self._stop_event.wait(AUDIO_SEND_INTERVAL):
                        break
                except IOError as e:
                    if "Invalid stream pointer" in str(e) or not self._stream_valid:
                        break
                    if self._stop_event.is_set() or not self._is_recording or self._stream_closed:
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

    def _handle_timeout(self):
        """处理音频发送超时，断开并准备重连"""
        print(f"音频发送超时（超过{UPLOAD_TIMEOUT}秒），准备重连...")
        self._connection_active = False  # 标记连接已断开
        
        # 停止当前连接
        if self._client:
            try:
                self._client.close()  # 关闭客户端连接
            except Exception as e:
                print(f"关闭客户端连接时出错: {e}")
        
        # 重置相关变量
        self._generator = None
        
        # 如果仍在录音状态，发送状态更新
        if self._is_recording and self._signals:
            self._signals.status_signal.emit(f"连接超时，等待新音频输入以重连...")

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
            if not self._connection_active and self._is_recording:
                print("检测到连接已断开，等待重连...")
                # 这里不抛出异常，因为我们会在有新音频时重连
            elif not self._stop_event.is_set() and self._stream_valid:
                traceback.print_exc()
            else:
                print(f"停止过程中捕获异常: {e}")
        finally:
            print("结果处理循环已结束")

    def _reconnect_if_needed(self):
        """如果连接已断开则重新连接"""
        if not self._connection_active and self._is_recording:
            print("检测到新的音频输入，尝试重连...")
            if self._signals:
                self._signals.status_signal.emit("正在重新连接服务端...")
            
            # 重新初始化连接
            try:
                if not self._client or not self._client.is_connected():
                    # 重新创建客户端（假设RtasrClient有is_connected方法）
                    self._client = RtasrClient(
                        app_id=APP_ID, 
                        api_key=API_KEY, 
                        role_type=2, 
                        pd="medical", 
                        vad_mdn=1000, 
                        lang="cn"
                    )
                    self._client.callback = self._listener
                    
                    # 重新创建流生成器
                    self._generator = self._client.stream(self._stream)
                    self._connection_active = True
                    self._last_audio_sent_time = time.time()
                    
                    if self._signals:
                        self._signals.status_signal.emit("已重新连接服务端")
                    print("重连成功")
            except Exception as e:
                print(f"重连失败: {e}")
                if self._signals:
                    self._signals.status_signal.emit(f"重连失败: {e}")

    def stop(self) -> None:
        with self._lock:
            if not self._is_recording or self._stop_event.is_set() or self._stream_closed:
                return
                
            # 发送停止信号，标记流为无效（阻止新的read）
            self._stop_event.set()
            self._stream_valid = False
            print("已发送停止信号，等待线程退出...")
    
            # 先停止导出音频录制（确保导出线程退出）
            self.export_recorder.stop_recording()
        
            # 等待结果处理线程退出
            if self._result_thread and self._result_thread.is_alive():
                self._result_thread.join(timeout=self._thread_join_timeout)
                if self._result_thread.is_alive():
                    print("结果线程未退出，强制结束")
    
            # 等待录音线程退出
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=self._thread_join_timeout)
                if self._thread.is_alive():
                    print("录音线程未退出，强制结束")
    
            # 关闭音频流（使用锁保护）
            with self._stream_close_lock:
                self._close_audio_stream()
                self._stream_closed_event.wait(timeout=self._thread_join_timeout)
    
            # 最后清理PyAudio资源
            self._cleanup_pyaudio()
            
            self._is_recording = False
            print("录音完全停止")

    def _cleanup_pyaudio(self):
        """安全清理PyAudio资源"""
        if self._pyaudio:
            try:
                # 检查是否还有未关闭的流
                for i in range(self._pyaudio.get_device_count()):
                    try:
                        self._pyaudio.close(stream_handle=i)
                    except:
                        pass
                # 延迟终止，确保所有流都已关闭
                QTimer.singleShot(100, self._pyaudio.terminate)
            except Exception as e:
                print(f"终止PyAudio错误: {e}")
            finally:
                self._pyaudio = None

    def _close_audio_stream(self) -> None:
        """专门用于关闭音频流的方法，设置流关闭标志"""
        if self._stream and not self._stream_closed:
            try:
                # 关闭主流
                if not self._stream.is_stopped():
                    self._stream.stop_stream()
                self._stream.close()
                print("主音频流已关闭")
                
                # 关闭VoiceprintStream的实时流
                if self._voiceprint_stream:
                    rt_stream = self._voiceprint_stream.realtime_stream
                    if rt_stream and not rt_stream.is_stopped():
                        rt_stream.stop_stream()
                    rt_stream.close()
                    print("Voiceprint实时流已关闭")
                    self._voiceprint_stream = None
                    
            except Exception as e:
                print(f"关闭流错误: {e}")
            finally:
                self._stream_closed = True
                self._stream = None
                self._stream_closed_event.set()
                
    def _cleanup_resources(self) -> None:
        """清理音频资源"""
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


# 声纹增强流类
class VoiceprintStream:
    """组合声纹和实时音频的流"""
    def __init__(self, voiceprint_path, pyaudio_instance, format, channels, rate, chunk_size):
        self.voiceprint_path = voiceprint_path
        self.pyaudio_instance = pyaudio_instance
        self.format = format
        self.channels = channels
        self.rate = rate
        self.chunk_size = chunk_size
        
        # 读取声纹数据
        self.voiceprint_data = self._load_voiceprint()
        self.voiceprint_index = 0
        self.voiceprint_sent = False
        
        # 创建实时音频流
        self.realtime_stream = pyaudio_instance.open(
            format=format,
            channels=channels,
            rate=rate,
            input=True,
            frames_per_buffer=chunk_size
        )
        
    def _load_voiceprint(self):
        """加载声纹文件"""
        try:
            with wave.open(self.voiceprint_path, 'rb') as wf:
                frames = wf.readframes(wf.getnframes())
                return frames
        except Exception as e:
            print(f"加载声纹失败: {e}")
            return b''
    
    def read(self, chunk_size, exception_on_overflow=True):
        """读取音频数据，先发送声纹，再发送实时音频"""
        # 检查实时流是否有效
        if self.voiceprint_sent and (not self.realtime_stream or self.realtime_stream.is_stopped()):
            return b''
        
        if not self.voiceprint_sent and self.voiceprint_data:
            # 发送声纹数据
            if self.voiceprint_index < len(self.voiceprint_data):
                end_index = min(self.voiceprint_index + chunk_size * 2, len(self.voiceprint_data))
                chunk = self.voiceprint_data[self.voiceprint_index:end_index]
                self.voiceprint_index = end_index
                
                # 补齐数据长度
                if len(chunk) < chunk_size * 2:
                    chunk += b'\x00' * (chunk_size * 2 - len(chunk))
                
                return chunk
            else:
                self.voiceprint_sent = True
                print("声纹发送完成，开始实时音频")
        
        # 发送实时音频（添加异常捕获）
        try:
            return self.realtime_stream.read(chunk_size, exception_on_overflow)
        except Exception as e:
            print(f"VoiceprintStream读取错误: {e}")
            return b''
    
    def is_realtime(self):
        """判断当前是否在发送实时音频"""
        return self.voiceprint_sent
    
    def is_stopped(self):
        return self.realtime_stream.is_stopped()
    
    def stop_stream(self):
        self.realtime_stream.stop_stream()
    
    def close(self):
        self.realtime_stream.close()


# --- UI 组件类 ---
class ModernButton(QPushButton):
    def __init__(self, text: str, primary: bool = True, icon: Optional[QIcon] = None) -> None:
        super().__init__(text)
        if icon: self.setIcon(icon); self.setIconSize(QSize(16, 16))
        style_base = "border: none; border-radius: {0}px; padding: {1}px {2}px; font-weight: 500; font-size: 14px; min-width: {3}px;"
        if primary:
            self.setStyleSheet(f"QPushButton {{ background-color: #007AFF; color: white; {style_base.format(22, 12, 24, 80)} }} QPushButton:hover {{ background-color: #0056CC; }} QPushButton:pressed {{ background-color: #004999; }} QPushButton:disabled {{ background-color: #E5E5EA; color: #8E8E93; }}")
        else:
            self.setStyleSheet(f"QPushButton {{ background-color: #8E8E93; color: white; {style_base.format(22, 12, 24, 80)} }} QPushButton:hover {{ background-color: #6D6D70; }} QPushButton:pressed {{ background-color: #48484A; }} QPushButton:disabled {{ background-color: #E5E5EA; color: #8E8E93; }}")

class ExportButton(ModernButton):
    def __init__(self, text: str = "导出会话") -> None:
        super().__init__(text, primary=False)
        self.setStyleSheet("""QPushButton { background-color: #34C759; color: white; border: none; border-radius: 18px; padding: 8px 16px; font-weight: 500; font-size: 12px; min-width: 80px; } QPushButton:hover { background-color: #28A745; } QPushButton:pressed { background-color: #1F8834; } QPushButton:disabled { background-color: #E5E5EA; color: #8E8E93; }""")
        self.setFixedSize(100, 36)

class VoiceprintButton(ModernButton):
    """医生声纹按钮"""
    def __init__(self, text: str = "医生声纹") -> None:
        super().__init__(text, primary=False)
        self.setStyleSheet("""QPushButton { background-color: #5856D6; color: white; border: none; border-radius: 18px; padding: 8px 16px; font-weight: 500; font-size: 12px; min-width: 80px; } QPushButton:hover { background-color: #4744B3; } QPushButton:pressed { background-color: #3633A0; } QPushButton:disabled { background-color: #E5E5EA; color: #8E8E93; }""")
        self.setFixedSize(100, 36)

class SettingsButton(QPushButton):
    def __init__(self) -> None:
        super().__init__()
        self.setIcon(QIcon.fromTheme("settings", QIcon()))  # 使用系统设置图标，如果没有则使用默认
        self.setIconSize(QSize(16, 16))
        self.setStyleSheet("""QPushButton { background-color: transparent; border: none; padding: 4px; } QPushButton:hover { background-color: #E5E5EA; border-radius: 4px; }""")
        self.setToolTip("设置本地导出目录")
        self.setFixedSize(30, 30)

class ChatBubble(QFrame):
    def __init__(self, text: str, role_id: int, is_temporary: bool = False) -> None:
        super().__init__()
        self._text = text
        self._role_id = role_id
        self._is_temporary = is_temporary
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        # 清除之前的布局
        if self.layout():
            QWidget().setLayout(self.layout())
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        
        # 角色名称：role_id=1→医生，其余→患者
        role_name = "医生" if self._role_id == 1 else ("患者" if self._role_id >= 2 else "系统")
        
        # 医生气泡靠右，患者气泡靠左
        if self._role_id == 1: 
            layout.addStretch(1)
        
        bubble = QLabel(f"（{role_name}）{self._text}")
        bubble.setWordWrap(True)
        bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        bubble.setFont(QFont("微软雅黑", 11))
        
        # 设置气泡样式 - 修复颜色显示问题
        if self._role_id == 1:  # 医生- 蓝色
            if self._is_temporary:
                bubble.setStyleSheet("background-color: #C7C7CC; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
            else:
                bubble.setStyleSheet("background-color: #007AFF; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        elif self._role_id >= 2:  # 患者- 绿色
            if self._is_temporary:
                bubble.setStyleSheet("background-color: #C7CCCA; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
            else:
                bubble.setStyleSheet("background-color: #34C759; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        else:  # 系统消息 - 灰色
            bubble.setStyleSheet("background-color: #F2F2F7; color: #8E8E93; border-radius: 18px; padding: 10px 14px; margin: 2px;")
        
        self.bubble_label = bubble  # 保存引用以便更新
        layout.addWidget(bubble)
        
        if self._role_id != 1: 
            layout.addStretch(1)
    
    def update_text(self, text: str):
        """更新气泡文本"""
        self._text = text
        if hasattr(self, 'bubble_label'):
            role_name = "医生" if self._role_id == 1 else ("患者" if self._role_id >= 2 else "系统")
            self.bubble_label.setText(f"（{role_name}）{text}")
    
    def set_complete(self):
        """将临时气泡转换为永久气泡"""
        if self._is_temporary:
            self._is_temporary = False
            # 直接更新样式而不是重建UI
            if hasattr(self, 'bubble_label'):
                if self._role_id == 1:  # 医生 - 蓝色
                    self.bubble_label.setStyleSheet("background-color: #007AFF; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")
                elif self._role_id >= 2:  # 患者 - 绿色  
                    self.bubble_label.setStyleSheet("background-color: #34C759; color: white; border-radius: 18px; padding: 10px 14px; margin: 2px;")


class ChatDisplay(QScrollArea):
    def __init__(self) -> None:
        super().__init__()
        self._current_temp_bubble: Optional[ChatBubble] = None
        self._current_role_id: int = 1
        
        # 创建悬浮层容器和中间结果Label
        self._floating_widget = QWidget(self)
        self._floating_widget.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self._floating_widget.setAttribute(Qt.WA_TranslucentBackground)
        self._floating_widget.hide()  # 默认隐藏
        
        # 创建中间结果Label并设置样式
        self._interim_label = QLabel()
        self._interim_label.setAlignment(Qt.AlignCenter)
        self._interim_label.setStyleSheet("""
            QLabel {
                background-color: #F5F5F7;
                color: #6D6D70;
                font-size: 16px;  /* 增大字体 */
                font-style: italic;
                border-radius: 16px;
                padding: 12px 20px;  /* 增大内边距 */
                max-width: 80%;  /* 限制宽度避免过长 */
            }
        """)
        
        # 将Label添加到悬浮层
        floating_layout = QHBoxLayout(self._floating_widget)
        floating_layout.setContentsMargins(0, 0, 0, 0)
        floating_layout.addStretch()
        floating_layout.addWidget(self._interim_label)
        floating_layout.addStretch()
        
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        
        self._container = QWidget()
        self._layout = QVBoxLayout(self._container)
        self._layout.setSpacing(8)
        self._layout.setContentsMargins(15, 15, 15, 15)
        
        # 对话气泡区域（通过Stretch控制气泡在下方）
        self._layout.addStretch(1)
        self.setWidget(self._container)
        
        # 滚动和样式配置
        QScroller.grabGesture(self.viewport(), QScroller.LeftMouseButtonGesture)
        self.setStyleSheet("""
            QScrollArea { background-color: white; border: 1px solid #E5E5EA; border-radius: 10px; } 
            QScrollBar:vertical { background-color: #F2F2F7; width: 8px; border-radius: 4px; } 
            QScrollBar::handle:vertical { background-color: #C7C7CC; border-radius: 4px; min-height: 20px; } 
            QScrollBar::handle:vertical:hover { background-color: #AEAEB2; }
        """)
    
    def resizeEvent(self, event):
        """重写大小变化事件，确保悬浮层始终居中"""
        super().resizeEvent(event)
        # 计算悬浮层位置：顶部下方20px，宽度与滚动区域相同
        if self._floating_widget.isVisible():
            self._floating_widget.setGeometry(0, 20, self.width(), 80)  # 增加高度以容纳更大的文字
            # 调整Label最大宽度为滚动区域的80%
            self._interim_label.setMaximumWidth(int(self.width() * 0.8))
    
    # 更新中间结果显示
    def update_interim_display(self, text: str):
        if text.strip():
            self._interim_label.setText(text)
            # 设置悬浮层大小和位置
            self._floating_widget.setGeometry(0, 20, self.width(), 80)  # 增加高度
            self._interim_label.setMaximumWidth(int(self.width() * 0.8))
            self._floating_widget.show()
        else:
            self._floating_widget.hide()
    
    # 原有方法保留
    def clear(self) -> None:
        self.update_interim_display("")  # 清空中间显示
        if self._current_temp_bubble:
            self._current_temp_bubble.deleteLater()
            self._current_temp_bubble = None
        while self._layout.count() > 1:  # 保留Stretch
            if item := self._layout.takeAt(0):  # 从气泡开始删除
                if widget := item.widget():
                    widget.deleteLater()
    
    def add_message(self, text: str, role_id: int) -> None:
        if text.strip():
            bubble = ChatBubble(text.strip(), role_id)
            # 插入到Stretch前面（气泡在中间Label下方）
            self._layout.insertWidget(self._layout.count() - 1, bubble)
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
    """主应用窗口，修复全屏显示错位问题"""
    def __init__(self) -> None:
        super().__init__()
        # 核心组件
        self.session_manager = SessionManager(SESSIONS_DIR)
        self._recorder = AudioRecorder()
        self._client: Optional[RtasrClient] = None
        self._listener: Optional[AsrListener] = None
        self._signals = SignalEmitter()
        
        self._server_thread: Optional[ServerThread] = None
        self._start_server()
        
        self.setFocusPolicy(Qt.StrongFocus)
        
        # 本地导出目录设置
        self._local_export_dir = DEFAULT_LOCAL_EXPORT_DIR
        if not os.path.exists(self._local_export_dir):
            os.makedirs(self._local_export_dir)
        
        # 状态变量
        self._current_session_id: Optional[str] = None
        self._is_processing_stop = False
        self._is_recording = False
        self._is_new_session = False
        self._session_operations_enabled = True
        self._is_fullscreen = False
        
        # 计时器
        self._silence_timer = QTimer(self)
        self._silence_timer.setSingleShot(True)
        self._server_info_timer = QTimer(self)
        self._server_info_timer.timeout.connect(self._update_server_info)
        self._server_info_timer.start(5000)
        
        # 中间结果2秒计时器
        self._interim_timer = QTimer(self)
        self._interim_timer.setSingleShot(True)
        self._interim_timer.setInterval(2000)  # 2秒超时
        self._interim_timer.timeout.connect(self._on_interim_timeout)
        # 当前中间结果的角色缓存
        self._current_interim_role = 1
        
        # 初始化UI
        self._init_ui()
        self._connect_signals()
        self._setup_waveform()
        
        # 启动时加载数据
        self._populate_session_list()
        self._update_server_info()
        self._update_fullscreen_btn_text()

    def _start_server(self):
        """启动文件共享服务器线程"""
        try:
            os.makedirs(DEFAULT_LOCAL_EXPORT_DIR, exist_ok=True)
            self._server_thread = ServerThread(port=SERVER_PORT)
            self._server_thread.start()
            print("文件共享服务器线程已启动")
        except Exception as e:
            print(f"启动服务器线程失败: {e}")
            QMessageBox.warning(self, "服务器错误", f"启动文件共享服务失败: {e}")

    def _stop_server(self):
        """停止文件共享服务器线程"""
        if self._server_thread and self._server_thread.is_alive():
            self._server_thread.stop()
            self._server_thread.join(timeout=2)
            print("文件共享服务器线程已停止")
        self._server_thread = None

    def _update_server_info(self):
        """更新服务器地址和WiFi信息"""
        wifi_name = SystemInfo.get_wifi_name()
        if self._server_thread and self._server_thread.is_alive():
            local_ip = SystemInfo.get_local_ip()
            server_url = f"http://{local_ip}:{SERVER_PORT}"
            server_text = f"会话文件共享地址: {server_url} | WiFi: {wifi_name}"
        else:
            server_text = f"文件共享服务未运行 | WiFi: {wifi_name}"
        self._server_info_label.setText(server_text)
        self._signals.server_info_updated.emit({"url": server_text})

    def _init_ui(self) -> None:
        """初始化UI，优化布局适配性"""
        self.setWindowTitle("门诊诊医患对话数据采集")
        self.setGeometry(100, 100, 1000, 700)
        self.setStyleSheet("QWidget { background-color: #FFFFFF; font-family: '微软雅黑', sans-serif; }")

        # 主布局使用QVBoxLayout确保垂直方向也能自适应
        main_layout = QVBoxLayout(self)
        
        # 设置拉伸因子
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setHandleWidth(5)
        
        # --- 左侧栏：会话管理 ---
        left_panel = QWidget()
        left_panel.setMinimumWidth(300)  # 设置最小宽度，避免全屏时被挤压
        left_panel.setMaximumWidth(400)  # 设置最大宽度，避免左侧过宽
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(10, 20, 10, 20)
        left_layout.setSpacing(10)
        
        # 会话标题+全屏按钮布局
        session_title_layout = QHBoxLayout()
        session_title_layout.setContentsMargins(0, 0, 0, 5)
        session_title_layout.setSpacing(8)
        
        self.session_title_label = QLabel("会话列表")
        self.session_title_label.setStyleSheet("font-size: 16px; font-weight: 600; color: #1D1D1F;")
        session_title_layout.addWidget(self.session_title_label)
        session_title_layout.addStretch(1)
        
        # 全屏/窗口切换按钮
        self._fullscreen_toggle_btn = ModernButton("全屏", primary=False)
        self._fullscreen_toggle_btn.setStyleSheet("""
            QPushButton { 
                border: 1px solid #E5E5EA; border-radius: 6px; 
                padding: 4px 8px; font-size: 12px;
                background-color: #F5F5F7; color: #1D1D1F;
                min-width: 60px;
            }
            QPushButton:hover { background-color: #E5E5EA; }
            QPushButton:disabled { background-color: #F5F5F7; color: #8E8E93; }
        """)
        self._fullscreen_toggle_btn.setToolTip("点击切换全屏/窗口模式")
        session_title_layout.addWidget(self._fullscreen_toggle_btn)
        
        left_layout.addLayout(session_title_layout)
        
        # 会话列表 - 使用QScrollArea确保内容过多时可滚动
        self._session_list_widget = QListWidget()
        self._session_list_widget.setStyleSheet("""
            QListWidget { border: 1px solid #E5E5EA; border-radius: 8px; } 
            QListWidget::item { padding: 8px; } 
            QListWidget::item:selected { background-color: #007AFF; color: white; }
        """)
        # 启用QScroller以支持触摸滑动
        QScroller.grabGesture(self._session_list_widget.viewport(), QScroller.LeftMouseButtonGesture)
        left_layout.addWidget(self._session_list_widget, 1)
        
        # 会话操作按钮
        session_btn_layout = QHBoxLayout()
        self._new_session_btn = ModernButton("新建会话", primary=True)
        self._delete_session_btn = ModernButton("删除会话", primary=False)
        session_btn_layout.addWidget(self._new_session_btn)
        session_btn_layout.addWidget(self._delete_session_btn)
        left_layout.addLayout(session_btn_layout)
        
        self.splitter.addWidget(left_panel)

        # --- 右侧栏：识别界面 ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 20, 10, 20)
        right_layout.setSpacing(15)

        # 顶部布局
        title_container = QWidget()
        title_layout = QVBoxLayout(title_container)
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(5)
        
        title = QLabel("门诊医患对话数据采集")
        title.setStyleSheet("font-size: 20px; font-weight: 600; color: #1D1D1F;")
        title_layout.addWidget(title)
        
        self._server_info_label = QLabel("服务器启动中...")
        self._server_info_label.setStyleSheet("font-size: 12px; color: #666666;")
        title_layout.addWidget(self._server_info_label)
        
        top_layout = QHBoxLayout()
        top_layout.addWidget(title_container)
        top_layout.addStretch(1)
        
        self._settings_btn = SettingsButton()
        top_layout.addWidget(self._settings_btn)
        top_layout.addSpacing(10)
        
        self._voiceprint_btn = VoiceprintButton("医生声纹")
        top_layout.addWidget(self._voiceprint_btn)
        top_layout.addSpacing(10)
        
        self._export_btn = ExportButton("导出会话")  # 修改按钮文本，明确包含音频
        self._export_btn.setEnabled(False)
        top_layout.addWidget(self._export_btn)
        
        right_layout.addLayout(top_layout)
        
        # 波形图 - 设置固定比例高度
        self._waveform_widget = pg.PlotWidget()
        self._waveform_widget.setMinimumHeight(60)
        self._waveform_widget.setMaximumHeight(120)  # 相对较小的最大高度，避免全屏时过高
        right_layout.addWidget(self._waveform_widget)
        
        # 聊天显示 - 占最大比例空间
        self._chat_display = ChatDisplay()
        right_layout.addWidget(self._chat_display, 1)  # 添加拉伸因子，确保占满空间
        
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
        
        self.splitter.addWidget(right_panel)
        # 设置初始分割比例，使用相对值而非绝对值
        self.splitter.setSizes([1, 3])
        
        # 添加分隔器到主布局，并设置拉伸因子
        main_layout.addWidget(self.splitter, 1)

    def _update_fullscreen_btn_text(self):
        """更新全屏按钮文本"""
        if self._is_fullscreen:
            self._fullscreen_toggle_btn.setText("窗口模式")
            self._fullscreen_toggle_btn.setToolTip("点击恢复为1000x700窗口模式")
        else:
            self._fullscreen_toggle_btn.setText("全屏模式")
            self._fullscreen_toggle_btn.setToolTip("点击切换为全屏模式")

    def _toggle_fullscreen_mode(self):
        """全屏/窗口切换逻辑，修复布局问题"""
        if self._is_recording:
            QMessageBox.information(self, "操作限制", "录音中无法切换全屏/窗口模式")
            return
        
        # 保存当前分割器比例，切换后恢复相同比例
        current_sizes = self.splitter.sizes()
        total = sum(current_sizes)
        left_ratio = current_sizes[0] / total if total > 0 else 0.25
        
        if self._is_fullscreen:
            # 切换到窗口模式
            self.showNormal()
            self.resize(1000, 700)
            # 居中窗口
            screen_geo = QApplication.desktop().availableGeometry()
            window_geo = self.frameGeometry()
            window_geo.moveCenter(screen_geo.center())
            self.move(window_geo.topLeft())
            self._is_fullscreen = False
            self._update_status("已切换为窗口模式（1000x700）")
        else:
            # 切换到全屏模式
            self.showFullScreen()
            self._is_fullscreen = True
            self._update_status("已切换为全屏模式")
        
        # 强制更新布局
        self._update_fullscreen_btn_text()
        QTimer.singleShot(10, lambda: self._restore_splitter_ratio(left_ratio))  # 延迟恢复比例
        self.updateGeometry()  # 强制更新窗口布局

    def _restore_splitter_ratio(self, left_ratio):
        """恢复分割器的比例，而不是固定大小"""
        if self.isFullScreen():
            total_width = self.width()
            left_width = int(total_width * left_ratio)
            right_width = total_width - left_width
            self.splitter.setSizes([left_width, right_width])

    def _adjust_splitter_ratio(self):
        """根据窗口大小调整分割器比例"""
        if self._is_fullscreen:
            total_width = self.width()
            # 保持左侧约25%，右侧约75%的比例
            left_width = int(total_width * 0.25)
            right_width = total_width - left_width
            self.splitter.setSizes([left_width, right_width])

    def showEvent(self, event):
        """窗口显示时初始化布局"""
        if not self._is_fullscreen:
            self.showFullScreen()
            self._is_fullscreen = True
            # 确保首次显示时布局正确
            QTimer.singleShot(100, self._adjust_splitter_ratio)  # 延迟调整，确保窗口已完全显示
            self._update_fullscreen_btn_text()
        super().showEvent(event)

    def resizeEvent(self, event):
        """窗口大小变化时调整布局"""
        super().resizeEvent(event)
        # 仅在窗口大小变化且是全屏状态时调整
        if self._is_fullscreen:
            self._adjust_splitter_ratio()
        # 强制子组件更新布局
        self.updateGeometry()

    def keyPressEvent(self, event):
        """ESC键退出全屏"""
        if event.key() == Qt.Key_Escape:
            if self._is_fullscreen:
                self._toggle_fullscreen_mode()
        super().keyPressEvent(event)

    def _setup_waveform(self):
        """初始化波形图，确保自适应大小"""
        self._waveform_widget.setBackground('#FFFFFF')
        self._waveform_widget.setYRange(-1, 1)
        self._waveform_widget.setMouseEnabled(x=False, y=False)
        self._waveform_widget.setStyleSheet("border: 1px solid #E5E5EA; border-radius: 8px;")
        
        plot_item = self._waveform_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)
        
        self._waveform_data = np.zeros(WAVEFORM_BUFFER_SIZE)
        self._waveform_line = self._waveform_widget.plot(
            self._waveform_data, 
            pen=pg.mkPen('#007AFF', width=1.5)
        )
        self._recorder.set_waveform_callback(self._update_waveform)
        self._recorder.set_signal_emitter(self._signals)  # 设置信号发射器

    def _connect_signals(self) -> None:
        """连接所有信号"""
        # 核心识别信号
        self._signals.start_signal.connect(self._on_recognition_start)
        self._signals.end_signal.connect(self._on_sentence_end)
        self._signals.change_signal.connect(self._on_result_change)
        self._signals.complete_signal.connect(self._on_recognition_complete)
        self._signals.error_signal.connect(self._on_recognition_error)
        self._signals.status_signal.connect(self._update_status)
        self._signals.new_message_signal.connect(self._add_conversation_record)
        self._signals.update_ui_signal.connect(self._update_ui)
        self._signals.thread_state_signal.connect(self._on_thread_state_change)
        
        # result_type相关信号
        self._signals.interim_result_signal.connect(self._on_interim_result)
        self._signals.final_result_signal.connect(self._on_final_result)
        self._silence_timer.timeout.connect(self._enable_controls_after_silence)
        
        # 中间结果显示和计时器控制
        self._signals.interim_display_signal.connect(self._chat_display.update_interim_display)
        self._signals.interim_timer_signal.connect(self._handle_interim_timer)
        
        # 会话管理信号
        self._new_session_btn.clicked.connect(self._create_new_session)
        self._delete_session_btn.clicked.connect(self._delete_selected_session)
        self._session_list_widget.currentItemChanged.connect(self._on_session_selection_changed)

        # 核心功能按钮信号
        self._start_btn.clicked.connect(self._start_recognition)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._export_btn.clicked.connect(self._export_conversation)
        self._settings_btn.clicked.connect(self._open_settings_dialog)
        self._voiceprint_btn.clicked.connect(self._open_voiceprint_dialog)
        self._fullscreen_toggle_btn.clicked.connect(self._toggle_fullscreen_mode)

    def _open_voiceprint_dialog(self):
        """打开医生声纹录制对话框"""
        dialog = DoctorVoiceprintDialog(self)
        dialog.voiceprint_saved.connect(self._on_voiceprint_saved)
        dialog.exec_()

    def _on_voiceprint_saved(self, file_path: str):
        """声纹保存成功回调"""
        self._update_status(f"医生声纹已保存: {file_path}")

    def _populate_session_list(self) -> None:
        """加载会话列表到UI"""
        self._session_list_widget.blockSignals(True)
        self._session_list_widget.clear()
        sessions = self.session_manager.list_sessions()
        for session in sessions:
            item = QListWidgetItem(f"创建于: {session['created_at']}")
            item.setData(Qt.UserRole, session['session_id'])
            self._session_list_widget.addItem(item)
        self._session_list_widget.blockSignals(False)

    def _create_new_session(self) -> None:
        """新建会话"""
        if not self._session_operations_enabled:
            QMessageBox.information(self, "操作限制", "正在录音中，请等待静音后再创建新会话")
            return
        
        new_session = self.session_manager.create_session()
        self._populate_session_list()
        for i in range(self._session_list_widget.count()):
            item = self._session_list_widget.item(i)
            if item.data(Qt.UserRole) == new_session['session_id']:
                self._session_list_widget.setCurrentItem(item)
                self._is_new_session = True
                break

    def _delete_selected_session(self) -> None:
        """删除选中会话"""
        if not self._session_operations_enabled:
            QMessageBox.information(self, "操作限制", "正在录音中，请等待静音后再删除会话")
            return
        
        current_item = self._session_list_widget.currentItem()
        if not current_item:
            QMessageBox.warning(self, "提示", "请先选择一个要删除的会话。")
            return

        reply = QMessageBox.question(
            self, "确认删除", 
            "确定要永久删除这个会话吗？此操作无法撤销。",
            QMessageBox.Yes | QMessageBox.No, 
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            session_id = current_item.data(Qt.UserRole)
            self.session_manager.delete_session(session_id)
            self._populate_session_list()
            self._chat_display.clear()
            self._current_session_id = None
            self._is_new_session = False
            self._update_control_buttons_state()

    def _on_session_selection_changed(self, current_item: QListWidgetItem) -> None:
        """切换选中会话"""
        if not self._session_operations_enabled:
            if hasattr(self, '_last_selected_item') and self._last_selected_item:
                self._session_list_widget.setCurrentItem(self._last_selected_item)
            return
        
        self._last_selected_item = current_item
        if self._is_recording:
            self._stop_recognition()

        if not current_item:
            self._current_session_id = None
            self._is_new_session = False
            self._chat_display.clear()
            self._update_control_buttons_state()
            return
        
        session_id = current_item.data(Qt.UserRole)
        self._current_session_id = session_id
        session_data = self.session_manager.load_session(session_id)
        self._is_new_session = False
        
        if session_data:
            try:
                created_time = datetime.datetime.strptime(session_data["created_at"], "%Y-%m-%d %H:%M:%S")
                if (datetime.datetime.now() - created_time).total_seconds() < 30:
                    self._is_new_session = True
            except:
                pass
        
        self._chat_display.clear()
        if session_data and "records" in session_data:
            for record in session_data["records"]:
                role_text = record.get("role", "系统")
                role_id = 0
                if "说话人" in role_text:
                    try:
                        role_id = int(role_text.replace("说话人", ""))
                    except:
                        role_id = 2
                elif role_text == "医生":
                    role_id = 1
                elif role_text == "患者":
                    role_id = 2
                
                if "===" in record.get("text", ""):
                    self._chat_display.add_system_message(f"[{record.get('timestamp')}] {record.get('text')}")
                else:
                    self._chat_display.add_message(record.get("text", ""), role_id)
        
        self._update_control_buttons_state()
        self._status_label.setText(f"已加载会话: {session_id}")

    def _update_control_buttons_state(self) -> None:
        """更新所有按钮启用状态"""
        if QThread.currentThread() != self.thread():
            self._signals.update_ui_signal.emit()
            return
        
        is_session_selected = self._current_session_id is not None

        # 会话操作按钮
        self._new_session_btn.setEnabled(self._session_operations_enabled and not self._is_recording)
        self._delete_session_btn.setEnabled(self._session_operations_enabled and is_session_selected and not self._is_recording)
        self._session_list_widget.setEnabled(self._session_operations_enabled)
        
        # 录音按钮
        allow_recording = is_session_selected and self._is_new_session and not self._is_processing_stop
        self._start_btn.setEnabled(allow_recording and not self._is_recording)
        self._stop_btn.setEnabled(self._is_recording and not self._is_processing_stop and self._session_operations_enabled)
        
        # 辅助按钮
        self._export_btn.setEnabled(is_session_selected and not self._is_recording)
        self._settings_btn.setEnabled(not self._is_recording)
        self._voiceprint_btn.setEnabled(not self._is_recording)
        self._fullscreen_toggle_btn.setEnabled(not self._is_recording)

    def _update_ui(self) -> None:
        """主线程更新UI"""
        self._update_control_buttons_state()

    def _on_thread_state_change(self, is_running: bool) -> None:
        """线程状态变化回调"""
        self._update_control_buttons_state()

    def _initialize_session(self) -> bool:
        """初始化识别会话"""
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
        """开始录音识别"""
        if not self._is_new_session:
            self._update_status("错误：仅新建会话允许录音操作")
            return
        
        if not self._current_session_id:
            self._update_status("错误：没有选中的会话")
            return
        
        if not self._initialize_session():
            return
        
        success, message = self._recorder.start(self._client, self._listener)
        if success:
            self._is_recording = True
            self._session_operations_enabled = False
            self._stop_btn.setEnabled(False)
            self._start_btn.setEnabled(False)
            self._update_status(message)
            
            if "(含医生声纹)" in message:
                self._chat_display.add_system_message("已加载医生声纹")
                self.session_manager.mark_voiceprint_sent(self._current_session_id)
        else:
            self._update_status(message)

    def _stop_recognition(self) -> None:
        """停止录音识别"""
        if not self._is_new_session:
            self._update_status("错误：仅新建会话允许录音操作")
            return
        
        if self._is_processing_stop:
            return
        
        self._is_processing_stop = True
        self._stop_btn.setEnabled(False)
        self._start_btn.setEnabled(False)
        QTimer.singleShot(0, self._perform_stop)

    def _perform_stop(self) -> None:
        """实际执行停止操作"""
        try:
            # 获取录制的音频数据
            audio_data = self._recorder.get_recorded_frames()
            
            # 将音频数据保存到会话对应的音频文件中
            if self._current_session_id and audio_data:
                self.session_manager.save_audio_to_session(self._current_session_id, audio_data)
            
            # 获取导出音频数据
            export_audio_data = self._recorder.export_recorder.stop_recording()
            
            self._recorder.stop()
            self._chat_display.update_interim_display("")  # 清除中间显示
            self._client = None
            self._listener = None
            
            self._is_new_session = False
            self._session_operations_enabled = True
            self._signals.status_signal.emit("已停止录音，当前会话转为历史会话（不可再次录音）")
            
            # 保存音频数据到实例变量，用于导出
            self._export_audio_data = export_audio_data
            
        except Exception as e:
            print(f"停止录音错误: {e}")
            self._signals.status_signal.emit(f"停止录音时出错: {e}")
        finally:
            self._is_recording = False
            self._is_processing_stop = False
            self._silence_timer.stop()
            self._signals.update_ui_signal.emit()

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        """保存对话记录"""
        if not self._current_session_id:
            return

        role_name = "系统" if role_id == 0 else ("医生" if role_id == 1 else "患者")
        record = {
            "timestamp": timestamp,
            "role": role_name,
            "text": text
        }
        self.session_manager.add_record_to_session(self._current_session_id, record)
        print(f"记录已保存到 {self._current_session_id}: {timestamp} | {role_name} | {text}")

    def _export_conversation(self) -> None:
        """导出会话，包含TXT文本、CSV文本和WAV音频"""
        if not self._current_session_id:
            QMessageBox.warning(self, "提示", "请先选择一个要导出的会话。")
            return
        
        
        target_dir = self._local_export_dir
        location_type = "本地目录"

        try:
            context = pyudev.Context()
            for device in context.list_devices(subsystem='block', ID_BUS='usb'):
                if device.get('DEVTYPE') == 'disk':
                    mount_point = self._get_linux_mount_point(device.device_node)
                    if mount_point:
                        target_dir = mount_point
                        location_type = "USB设备"
                        break  # 只取第一个USB设备
        except Exception as e:
            print(f"检测USB设备失败: {e}")
    
        
        # 确保目录存在
        if not os.path.exists(target_dir):
            try:
                os.makedirs(target_dir)
            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法创建导出目录: {e}")
                return

        session_data = self.session_manager.load_session(self._current_session_id)
        if not session_data or not session_data.get("records"):
            QMessageBox.information(self, "提示", "当前会话没有记录可导出。")
            return

        # 创建会话文件夹
        export_folder = os.path.join(target_dir, self._current_session_id)
        os.makedirs(export_folder, exist_ok=True)

        # 导出TXT文本记录
        txt_path = os.path.join(export_folder, f"{self._current_session_id}.txt")
        try:
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write("=" * 50 + "\n")
                f.write(f"              医患对话记录\n")
                f.write(f"              会话ID: {session_data.get('session_id')}\n")
                f.write(f"              创建时间: {session_data.get('created_at')}\n")
                if session_data.get('has_doctor_voiceprint'):
                    f.write(f"              包含医生声纹: 是\n")
                f.write("=" * 50 + "\n\n")

                for record in session_data["records"]:
                    role_name = record.get("role", "系统")
                    if "说话人" in role_name:
                        try:
                            role_id = int(role_name.replace("说话人", ""))
                            role_name = "医生" if role_id == 1 else "患者"
                        except:
                            role_name = "患者"

                    if "===" in record.get("text", ""):
                        f.write(f"【系统】{record['text']}\n\n")
                    else:
                        f.write(f"[{record['timestamp']}]\n")
                        f.write(f"{role_name}：{record['text']}\n\n")

                f.write("=" * 50 + "\n")
                f.write(f"              记录结束\n")
                f.write(f"              导出时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 50 + "\n")
        except Exception as e:
            self._chat_display.add_system_message(f"TXT 导出失败: {e}")
            return

        # 导出CSV文本记录
        csv_path = os.path.join(export_folder, f"{self._current_session_id}.csv")
        try:
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                # 写入CSV头部
                writer.writerow(['Timestamp', 'Role', 'Text'])
                
                for record in session_data["records"]:
                    role_name = record.get("role", "系统")
                    if "说话人" in role_name:
                        try:
                            role_id = int(role_name.replace("说话人", ""))
                            role_name = "医生" if role_id == 1 else "患者"
                        except:
                            role_name = "患者"
                    
                    # 过滤系统消息（如开始/结束标志）
                    if "===" not in record.get("text", ""):
                        writer.writerow([record['timestamp'], role_name, record['text']])
        except Exception as e:
            self._chat_display.add_system_message(f"CSV 导出失败: {e}")
            return
        
        # 导出WAV音频文件
        wav_path = os.path.join(export_folder, f"{self._current_session_id}.wav")
        try:
            # 从会话对应的音频文件中读取数据
            session_audio_path = self.session_manager.get_audio_path(self._current_session_id)
            if os.path.exists(session_audio_path):
                # 读取会话音频文件
                with wave.open(session_audio_path, 'rb') as rf:
                    frames = rf.readframes(rf.getnframes())
                
                # 写入导出目录的WAV文件
                with wave.open(wav_path, 'wb') as wf:
                    wf.setnchannels(CHANNELS)
                    wf.setsampwidth(pyaudio.get_sample_size(AUDIO_FORMAT))
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(frames)
                
                self._chat_display.add_system_message(f"音频文件已保存: {wav_path}")
            else:
                self._chat_display.add_system_message("没有找到录音数据，跳过WAV导出")
                wav_path = None  # 没有录音数据就跳过
        except Exception as e:
            self._chat_display.add_system_message(f"WAV 导出失败: {e}")
            wav_path = None

        # 导出完成反馈
        msg = f"会话已导出至{location_type}:\n{export_folder}"
        msg += f"\n包含 {os.path.basename(txt_path)}、{os.path.basename(csv_path)}"
        if wav_path:
            msg += f" 和 {os.path.basename(wav_path)}"
            
        self._chat_display.add_system_message(msg)
        QMessageBox.information(self, "导出成功", msg)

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
    
    def _open_settings_dialog(self):
        """打开本地导出目录设置对话框"""
        dialog = LocalExportDirDialog(self._local_export_dir, self)
        if dialog.exec_():
            new_dir = dialog.get_selected_dir()
            if new_dir and new_dir != self._local_export_dir:
                if os.path.isdir(new_dir) or os.path.exists(new_dir):
                    self._local_export_dir = new_dir
                    self._update_status(f"本地导出目录已设置为: {new_dir}")
                else:
                    try:
                        os.makedirs(new_dir)
                        self._local_export_dir = new_dir
                        self._update_status(f"本地导出目录已创建并设置为: {new_dir}")
                    except Exception as e:
                        QMessageBox.critical(self, "错误", f"无法创建目录: {e}")

    # --- 中间结果计时器处理 ---
    def _handle_interim_timer(self, text: str, role_id: int):
        if role_id == -1:  # 停止计时器（会话结束/片段结束）
            self._interim_timer.stop()
            self._current_interim_role = 1
        else:  # 启动/重置计时器（新的中间结果）
            if text.strip():
                self._current_interim_role = role_id
                self._interim_timer.stop()  # 先停止避免重复计时
                self._interim_timer.start()  # 重启2秒

    def _on_interim_timeout(self):
        # 获取当前中间结果文本
        interim_text = self._chat_display._interim_label.text().strip()
        if not interim_text:
            return
        
        # 隐藏中间显示
        self._chat_display.update_interim_display("")
        # 生成时间戳
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        # 添加到对话界面
        self._chat_display.add_message(interim_text, self._current_interim_role)
        # 保存到会话记录
        self._add_conversation_record(interim_text, self._current_interim_role, current_time)
        # 触发最终结果信号
        self._signals.final_result_signal.emit()

    # --- result_type相关逻辑 ---
    def _on_interim_result(self):
        if self._is_recording:
            self._stop_btn.setEnabled(False)
            self._session_operations_enabled = False
            self._silence_timer.stop()
            self._update_status("正在识别中...")
            self._update_control_buttons_state()

    def _on_final_result(self):
        if self._is_recording:
            self._silence_timer.start(SILENCE_TIMEOUT)
            self._update_status("等待说话间隙...")

    def _enable_controls_after_silence(self):
        if self._is_recording and not self._is_processing_stop:
            self._stop_btn.setEnabled(True)
            self._session_operations_enabled = True
            self._update_status("可以停止录音或操作会话")
            self._update_control_buttons_state()

    # --- 其他UI更新方法 ---
    def _on_recognition_start(self, _: dict) -> None:
        self._chat_display.add_system_message("开始识别...")

    def _on_result_change(self, text: str, role_id: int) -> None:
        pass

    def _on_sentence_end(self, text: str, role_id: int) -> None:
        self._chat_display.add_message(text, role_id)
    
    def _on_recognition_complete(self, _: dict) -> None:
        self._chat_display.add_system_message("识别完成")
        self._is_new_session = False
        self._session_operations_enabled = True
        self._stop_recognition()
        
    def _on_recognition_error(self, response: dict) -> None:
        self._chat_display.add_system_message(f"识别失败: {response.get('message', '未知错误')}")
        self._is_new_session = False
        self._session_operations_enabled = True
        self._stop_recognition()
        
    def _update_status(self, message: str) -> None:
        self._status_label.setText(message)

    def _update_waveform(self, data: np.ndarray) -> None:
        self._waveform_line.setData(data)
    
    def closeEvent(self, event) -> None:
        """窗口关闭时清理资源"""
        if self._is_processing_stop:
            event.ignore()
            return
            
        if self._is_recording:
            self._stop_recognition()
            time.sleep(0.5)
        
        self._stop_server()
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
