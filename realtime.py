import sys
import threading
import time
import json
import datetime
import traceback
import os
import pyaudio
import numpy as np
import faulthandler
import queue
from xfyunsdkspeech.rtasr_client import RtasrClient, RtasrCallback
from dotenv import load_dotenv

faulthandler.enable()

# 加载环境变量
load_dotenv()

# 配置参数
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')

# 音频参数
CHUNK_SIZE = 1280
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
AUDIO_SEND_INTERVAL = 0.04

class AsrListener(RtasrCallback):
    """语音识别结果回调处理器"""
    def __init__(self):
        super().__init__()
        self._cache = {}
        self._current_idx = -1
        self._segment_ended = {}
        self._last_valid_rl = 1  # 最后一次有效角色ID
        
    def chunk(self, chunk: str, **kwargs) -> None:
        try:
            if not chunk or not isinstance(chunk, str):
                return
                
            # 解析JSON结果
            try:
                data = json.loads(chunk)
            except json.JSONDecodeError:
                return
                
            # 错误处理
            if "code" in data and data["code"] != 0:
                print(f"识别错误: {data.get('message', '未知错误')}")
                return
                
            # 会话开始
            if "ls" in data and data["ls"] is True:
                self._cache.clear()
                self._current_idx = -1
                self._segment_ended.clear()
                self._last_valid_rl = 1
                print("\n=== 会话开始 ===")
                return
                
            # 处理识别结果
            if "cn" in data and "st" in data["cn"]:
                cn_data = data["cn"]
                result_type = str(cn_data["st"]["type"])  # 0=最终段,1=中间段,2=会话结束
                seg_id = data.get("seg_id", self._current_idx + 1)
                full_text = ""
                current_rls = []
                
                if seg_id not in self._segment_ended:
                    self._segment_ended[seg_id] = False
                
                # 提取文本和角色信息
                if "rt" in cn_data["st"]:
                    for rt_item in cn_data["st"]["rt"]:
                        if "ws" in rt_item:
                            for ws_item in rt_item["ws"]:
                                if "cw" in ws_item:
                                    for cw_item in ws_item["cw"]:
                                        word = cw_item.get("w", "").strip()
                                        if word:
                                            full_text += word
                                        current_rls.append(int(cw_item.get("rl", 0)))
                
                full_text = full_text.strip()
                if not full_text:
                    return
                
                # 确定角色
                current_role = self._last_valid_rl
                for rl in current_rls:
                    if rl != 0:
                        current_role = rl
                        self._last_valid_rl = rl
                        break
                
                current_time = datetime.datetime.now().strftime("%H:%M:%S")
                
                # 中间结果
                if result_type == "1":
                    print(f"\r[{current_time}] 识别中: {full_text}", end="")
                
                # 最终结果
                elif result_type in ("0", "2") and not self._segment_ended[seg_id]:
                    self._segment_ended[seg_id] = True
                    role_name = "医生" if current_role == 1 else "患者"
                    print(f"\n[{current_time}] {role_name}: {full_text}")
                
                # 会话结束
                if result_type == "2":
                    print("\n=== 会话结束 ===")
        
        except Exception:
            traceback.print_exc()

class AudioRecorder:
    """音频录制器，增加错误处理"""
    def __init__(self):
        self._is_recording = False
        self._pyaudio = None
        self._stream = None
        self._client = None
        self._listener = None
        self._thread = None
        self._result_thread = None
        self._frames = []
        self._stop_event = threading.Event()
        self._device_index = None  # 音频设备索引
        self._audio_queue = queue.Queue()  # 队列用于安全地在不同线程间传递音频数据
        self._audio_data_event = threading.Event()  # 事件用于通知有新的音频数据
        
    def list_audio_devices(self):
        """列出可用的音频输入设备"""
        p = pyaudio.PyAudio()
        info = p.get_host_api_info_by_index(0)
        numdevices = info.get('deviceCount', 0)
        
        devices = []
        print("\n可用的音频输入设备:")
        for i in range(0, numdevices):
            if (p.get_device_info_by_host_api_device_index(0, i).get('maxInputChannels')) > 0:
                device_name = p.get_device_info_by_host_api_device_index(0, i).get('name')
                devices.append((i, device_name))
                print(f"  设备 {i}: {device_name}")
        
        p.terminate()
        return devices
    
    def set_device(self, device_index):
        """设置要使用的音频设备"""
        self._device_index = device_index
    
    def start(self, client: RtasrClient, listener: AsrListener) -> tuple[bool, str]:
        if self._is_recording:
            return False, "已经在录音中"
            
        try:
            self._stop_event.clear()
            self._audio_queue.queue.clear()  # 清空队列
            self._frames = []
            self._client = client
            self._listener = listener
            self._is_recording = True
            
            # 初始化音频
            self._pyaudio = pyaudio.PyAudio()
            
            # 打开音频流，增加错误处理
            stream_kwargs = {
                'format': AUDIO_FORMAT,
                'channels': CHANNELS,
                'rate': SAMPLE_RATE,
                'input': True,
                'frames_per_buffer': CHUNK_SIZE,
                'input_device_index': self._device_index
            }
            
            try:
                self._stream = self._pyaudio.open(**stream_kwargs)
            except OSError as e:
                return False, f"无法打开音频设备: {str(e)}. 尝试使用默认设备..."
            
            # 获取设备名称
            if self._device_index is not None:
                device_info = self._pyaudio.get_device_info_by_index(self._device_index)
            else:
                device_info = self._pyaudio.get_default_input_device_info()
            device_name = device_info.get('name', '未知设备')
            
            # 启动录音和处理线程
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()
            
            self._result_thread = threading.Thread(target=self._process_results, daemon=True)
            self._result_thread.start()
            
            return True, f"录音开始，使用设备: {device_name}"
            
        except Exception as e:
            traceback.print_exc()
            self._cleanup()
            return False, f"录音启动失败: {str(e)}"
    
    def _record_loop(self):
        """录音循环 - 将音频数据放入队列"""
        try:
            while not self._stop_event.is_set() and self._is_recording:
                if not self._stream or self._stream.is_stopped():
                    break
                    
                try:
                    # 读取音频数据，增加异常处理
                    data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    # 将音频数据放入队列
                    self._audio_queue.put(data)
                    # 设置事件通知有新数据
                    self._audio_data_event.set()
                except OSError as e:
                    print(f"\n音频读取错误: {e}")
                    break
                
                if self._stop_event.wait(AUDIO_SEND_INTERVAL):
                    break
        except Exception as e:
            print(f"录音循环错误: {e}")
        finally:
            # 发送结束信号
            self._audio_queue.put(None)  # None 作为结束信号
            self._audio_data_event.set()
    
    def _process_results(self):
        """处理结果循环 - 从队列中获取音频数据并发送给ASR服务"""
        if not self._client or not self._listener:
            return
            
        try:
            # 创建一个生成器函数，从队列中读取音频数据
            def audio_generator():
                while not self._stop_event.is_set():
                    try:
                        # 等待直到有数据可用
                        data = self._audio_queue.get(timeout=1.0)
                        if data is None:  # 结束信号
                            break
                        yield data
                    except queue.Empty:
                        continue
            
            # 使用生成器作为音频源
            generator = self._client.stream(audio_generator())
            for result in generator:
                if self._stop_event.is_set() or not self._is_recording:
                    break
                if result:
                    self._listener.chunk(result)
        except Exception as e:
            if not self._stop_event.is_set():
                print(f"处理结果错误: {e}")
        finally:
            # 通知ASR客户端停止接收数据
            try:
                self._client.close()
            except:
                pass
    
    def stop(self):
        """停止录音并清理资源"""
        if not self._is_recording:
            return
            
        self._stop_event.set()
        self._is_recording = False
        
        # 停止音频流
        try:
            if self._stream:
                try:
                    if not self._stream.is_stopped():
                        self._stream.stop_stream()
                    self._stream.close()
                except Exception as e:
                    print(f"关闭音频流错误: {e}")
                self._stream = None
        except Exception:
            pass
        
        # 清空队列
        try:
            while True:
                self._audio_queue.get_nowait()
        except queue.Empty:
            pass
        
        # 等待线程结束
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)  # 增加超时时间
            
        if self._result_thread and self._result_thread.is_alive():
            self._result_thread.join(timeout=2.0)  # 增加超时时间
            
        self._cleanup()
    
    def _cleanup(self):
        """清理资源"""
        try:
            if self._pyaudio:
                self._pyaudio.terminate()
                self._pyaudio = None
        except Exception as e:
            print(f"清理音频资源错误: {e}")
        
        self._client = None
        self._listener = None

def main():
    """主函数"""
    # 捕获所有异常，避免段错误导致的程序直接退出
    try:
        # 检查配置
        if not APP_ID or not API_KEY:
            print("错误: 请在.env文件中配置APP_ID和API_KEY")
            return
        
        # 初始化识别器
        recorder = AudioRecorder()
        listener = AsrListener()
        
        # 列出并选择音频设备
        devices = recorder.list_audio_devices()
        if devices:
            try:
                selected = input("请输入要使用的设备编号 (默认按回车): ")
                if selected.strip().isdigit():
                    recorder.set_device(int(selected.strip()))
            except ValueError:
                print("使用默认音频设备")
        
        client = RtasrClient(
            app_id=APP_ID,
            api_key=API_KEY,
            role_type=2,
            pd="medical",
            vad_mdn=1000,
            lang="cn"
        )
        client.callback = listener
        
        print("\n语音识别程序已启动")
        print("输入 'start' 开始录音, 'stop' 停止录音, 'exit' 退出程序")
        
        while True:
            try:
                command = input("> ").strip().lower()
                
                if command == 'start':
                    if not recorder._is_recording:
                        success, msg = recorder.start(client, listener)
                        print(msg)
                    else:
                        print("已经在录音中")
                        
                elif command == 'stop':
                    if recorder._is_recording:
                        recorder.stop()
                        print("录音已停止")
                    else:
                        print("没有在录音")
                        
                elif command == 'exit':
                    if recorder._is_recording:
                        recorder.stop()
                    print("程序已退出")
                    break
                    
                else:
                    print("未知命令，请输入 'start', 'stop' 或 'exit'")
                    
            except KeyboardInterrupt:
                print("\n接收到中断信号")
                if recorder._is_recording:
                    recorder.stop()
                print("程序已退出")
                break
            except Exception as e:
                print(f"命令处理错误: {e}")
                traceback.print_exc()
                
    except Exception as e:
        print(f"程序错误: {e}")
        traceback.print_exc()
    finally:
        try:
            # 确保在退出时停止录音
            if 'recorder' in locals():
                if recorder._is_recording:
                    recorder.stop()
        except:
            pass

if __name__ == '__main__':
    main()



