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
from queue import Queue, Empty

from xfyunsdkspeech.rtasr_client import RtasrClient, RtasrCallback
from dotenv import load_dotenv

# 启用段错误跟踪
faulthandler.enable()

# 加载环境变量
load_dotenv()

# 配置参数
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')

# 音频参数（与讯飞医疗SDK要求一致：16kHz、单声道、16bit）
CHUNK_SIZE = 1024
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
AUDIO_SEND_INTERVAL = 0.02
QUEUE_MAX_SIZE = 100  # 防止音频数据堆积


class AsrListener(RtasrCallback):
    """语音识别结果回调处理器"""
    def __init__(self):
        super().__init__()
        self._cache = {}
        self._current_idx = -1
        self._segment_ended = {}
        self._last_valid_rl = 1  # 1=医生，其他=患者（SDK医疗场景默认）
        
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
                result_type = cn_data["st"]["type"]  # 0=最终段,1=中间段,2=会话结束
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
                
                # 确定角色（rl=0时沿用上次有效角色）
                current_role = self._last_valid_rl
                for rl in current_rls:
                    if rl != 0:
                        current_role = rl
                        self._last_valid_rl = rl
                        break
                
                current_time = datetime.datetime.now().strftime("%H:%M:%S")
                
                # 中间结果（覆盖刷新）
                if result_type == "1":
                    print(f"\r[{current_time}] 识别中: {full_text}", end="")
                    sys.stdout.flush()  # 强制刷新输出，避免卡顿
                
                # 最终结果（换行显示）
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
    """音频录制器：队列解耦多线程，适配SDK接口"""
    def __init__(self):
        self._is_recording = False
        self._pyaudio = None
        self._stream = None
        self._client = None
        self._listener = None
        self._record_thread = None  # 录音→存队列
        self._process_thread = None  # 取队列→调用SDK
        self._audio_queue = Queue(maxsize=QUEUE_MAX_SIZE)
        self._stop_event = threading.Event()
        self._device_index = None
        self._lock = threading.Lock()  # 保护音频流操作

    def list_audio_devices(self):
        """列出所有可用音频输入设备"""
        p = pyaudio.PyAudio()
        info = p.get_host_api_info_by_index(0)
        numdevices = info.get('deviceCount', 0)
        
        devices = []
        print("\n可用的音频输入设备:")
        for i in range(numdevices):
            dev_info = p.get_device_info_by_host_api_device_index(0, i)
            if dev_info.get('maxInputChannels', 0) > 0:
                device_name = dev_info.get('name', '未知设备')
                devices.append((i, device_name))
                print(f"  设备 {i}: {device_name}")
        
        p.terminate()
        return devices

    def set_device(self, device_index):
        """设置目标音频设备索引"""
        self._device_index = device_index

    def _abort_stream(self):
        """强制中断阻塞的音频读取（解决stop()时的段错误）"""
        with self._lock:
            if self._stream and not self._stream.is_closed():
                try:
                    self._stream.abort()
                    print("✅ 音频流已强制中断")
                except Exception as e:
                    print(f"⚠️  中断音频流错误: {e}")

    def _record_loop(self):
        """录音线程：仅负责读取音频并存入队列"""
        try:
            while not self._stop_event.is_set() and self._is_recording:
                with self._lock:
                    # 检查流状态，避免操作已关闭的流
                    if not self._stream or self._stream.is_stopped() or self._stream.is_closed():
                        print("❌ 音频流不可用，录音线程退出")
                        break
                    
                    try:
                        # 读取音频数据（exception_on_overflow=False避免缓冲区溢出）
                        data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                        # 存入队列（满时阻塞，避免内存溢出）
                        if not self._stop_event.is_set():
                            self._audio_queue.put(data, block=True, timeout=1.0)
                    except OSError as e:
                        # 捕获abort()导致的中断，正常退出
                        print(f"\n⚠️  音频读取中断: {e}")
                        break
                    except Exception as e:
                        print(f"\n❌ 录音错误: {e}")
                        self.stop()
                        break
                
                # 控制录音频率，避免CPU占用过高
                time.sleep(AUDIO_SEND_INTERVAL)
        except Exception as e:
            print(f"❌ 录音线程异常: {e}")
            traceback.print_exc()
        finally:
            self._is_recording = False
            print("🔧 录音线程已清理")

    def _process_loop(self):
        """处理线程：从队列取数据，调用SDK获取识别结果"""
        try:
            if not self._client or not self._listener:
                print("❌ SDK客户端或监听器未初始化")
                return
            
            # 音频生成器：供SDK的stream()方法读取数据
            def audio_generator():
                while not self._stop_event.is_set():
                    try:
                        # 从队列取数据（超时1秒，避免无限阻塞）
                        data = self._audio_queue.get(block=True, timeout=1.0)
                        yield data
                        self._audio_queue.task_done()  # 标记任务完成
                    except Empty:
                        # 队列空且停止标志已设置，退出生成器
                        if self._stop_event.is_set():
                            break
                        continue
                    except Exception as e:
                        print(f"⚠️  队列读取错误: {e}")
                        if self._stop_event.is_set():
                            break
            
            # 调用SDK的stream()方法（传入生成器，而非直接传流）
            for result in self._client.stream(audio_generator()):
                if self._stop_event.is_set() or not self._is_recording:
                    break
                if result:
                    self._listener.chunk(result)
        
        except Exception as e:
            if not self._stop_event.is_set():
                print(f"❌ 结果处理异常: {e}")
                traceback.print_exc()
        finally:
            print("🔧 结果处理线程已清理")

    def start(self, client: RtasrClient, listener: AsrListener) -> tuple[bool, str]:
        """启动录音和处理流程"""
        if self._is_recording:
            return False, "已经在录音中"
            
        try:
            self._stop_event.clear()
            self._client = client
            self._listener = listener
            self._is_recording = True
            
            # 初始化PyAudio
            self._pyaudio = pyaudio.PyAudio()
            
            # 打开音频流（带错误处理）
            stream_kwargs = {
                'format': AUDIO_FORMAT,
                'channels': CHANNELS,
                'rate': SAMPLE_RATE,
                'input': True,
                'frames_per_buffer': CHUNK_SIZE,
                'input_device_index': self._device_index,
                'start': False  # 手动启动流，避免提前占用
            }
            
            try:
                with self._lock:
                    self._stream = self._pyaudio.open(** stream_kwargs)
                    self._stream.start_stream()  # 启动流
            except OSError as e:
                self._cleanup()
                return False, f"无法打开音频设备: {str(e)}（建议选择USB设备）"
            
            # 获取设备名称
            if self._device_index is not None:
                dev_info = self._pyaudio.get_device_info_by_index(self._device_index)
            else:
                dev_info = self._pyaudio.get_default_input_device_info()
            device_name = dev_info.get('name', '未知设备')
            
            # 启动双线程（队列解耦，避免资源竞争）
            self._record_thread = threading.Thread(target=self._record_loop, daemon=True)
            self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
            self._record_thread.start()
            self._process_thread.start()
            
            return True, f"录音开始，使用设备: {device_name}"
            
        except Exception as e:
            traceback.print_exc()
            self._cleanup()
            return False, f"录音启动失败: {str(e)}"

    def stop(self):
        """停止录音并释放所有资源"""
        if not self._is_recording:
            return
            
        print("\n📌 开始停止录音，释放资源...")
        self._stop_event.set()
        self._is_recording = False
        
        # 1. 清空音频队列（避免处理线程继续阻塞）
        try:
            while not self._audio_queue.empty():
                self._audio_queue.get_nowait()
                self._audio_queue.task_done()
            print("✅ 音频队列已清空")
        except Exception as e:
            print(f"⚠️  清空队列错误: {e}")
        
        # 2. 强制中断音频流（关键：解决read()阻塞导致的段错误）
        self._abort_stream()
        
        # 3. 关闭音频流和PyAudio
        with self._lock:
            # 关闭音频流
            try:
                if self._stream and not self._stream.is_closed():
                    if not self._stream.is_stopped():
                        self._stream.stop_stream()
                    self._stream.close()
                    print("✅ 音频流已关闭")
            except Exception as e:
                print(f"⚠️  关闭音频流错误: {e}")
            finally:
                self._stream = None
            
            # 终止PyAudio
            try:
                if self._pyaudio:
                    self._pyaudio.terminate()
                    print("✅ PyAudio已终止")
            except Exception as e:
                print(f"⚠️  终止PyAudio错误: {e}")
            finally:
                self._pyaudio = None
        
        # 4. 等待线程退出（超时2秒，避免死锁）
        if self._record_thread and self._record_thread.is_alive():
            self._record_thread.join(timeout=2.0)
            print("✅ 录音线程已退出" if not self._record_thread.is_alive() else "⚠️  录音线程超时退出")
        
        if self._process_thread and self._process_thread.is_alive():
            self._process_thread.join(timeout=2.0)
            print("✅ 结果处理线程已退出" if not self._process_thread.is_alive() else "⚠️  结果处理线程超时退出")
        
        # 5. 停止SDK（调用SDK标准停止方法）
        if self._client:
            try:
                self._client.stop()
                print("✅ SDK已停止")
            except Exception as e:
                print(f"⚠️  停止SDK错误: {e}")
        
        self._cleanup()
        print("📌 录音停止流程完成")

    def _cleanup(self):
        """最终资源清理（防止内存泄漏）"""
        self._client = None
        self._listener = None
        # 再次清空队列（双重保险）
        try:
            while not self._audio_queue.empty():
                self._audio_queue.get_nowait()
        except:
            pass
        print("🔧 所有资源已完全清理")


def main():
    """主程序入口"""
    try:
        # 检查环境变量配置
        if not APP_ID or not API_KEY:
            print("❌ 错误: 请在.env文件中配置APP_ID和API_KEY（从讯飞控制台获取）")
            return
        
        # 初始化核心组件
        recorder = AudioRecorder()
        listener = AsrListener()
        
        # 列出并选择音频设备（优先推荐USB设备）
        devices = recorder.list_audio_devices()
        if devices:
            # 自动检测USB设备（医疗场景常用外接麦克风）
            usb_device = next((dev for dev in devices if "USB" in dev[1]), None)
            if usb_device:
                usb_idx, usb_name = usb_device
                print(f"\n✨ 推荐使用USB音频设备（编号 {usb_idx}: {usb_name}）")
                selected = input(f"请输入要使用的设备编号（默认 {usb_idx}）: ") or str(usb_idx)
            else:
                selected = input("请输入要使用的设备编号（默认按回车）: ")
            
            # 验证输入并设置设备
            if selected.strip().isdigit():
                recorder.set_device(int(selected.strip()))
            else:
                print("⚠️  输入无效，使用系统默认音频设备（可能不稳定）")
        
        # 初始化讯飞RTASR客户端（移除不支持的sample_rate参数）
        client = RtasrClient(
            app_id=APP_ID,
            api_key=API_KEY,
            role_type=2,  # 2=医患对话（讯飞医疗SDK固定值）
            pd="medical",  # 医疗领域（必须指定，否则识别效果异常）
            vad_mdn=1000,  # 语音端点检测：静音1000ms后判定为段结束
            lang="cn"      # 中文识别
        )
        client.callback = listener
        
        # 启动交互循环
        print("\n🚀 讯飞医疗实时语音识别程序已启动")
        print("📝 操作指令: 'start'=开始录音, 'stop'=停止录音, 'exit'=退出程序")
        
        while True:
            try:
                command = input("> ").strip().lower()
                
                if command == 'start':
                    if not recorder._is_recording:
                        success, msg = recorder.start(client, listener)
                        print(f"📢 {msg}")
                    else:
                        print("⚠️  已在录音中，无需重复启动")
                        
                elif command == 'stop':
                    if recorder._is_recording:
                        recorder.stop()
                        print("📢 录音已停止")
                    else:
                        print("⚠️  未在录音中，无需停止")
                        
                elif command == 'exit':
                    if recorder._is_recording:
                        recorder.stop()
                    print("👋 程序已正常退出")
                    break
                    
                else:
                    print("❓ 未知指令，请输入 'start'、'stop' 或 'exit'")
                    
            except KeyboardInterrupt:
                # 捕获Ctrl+C，优雅退出
                print("\n🔌 接收到中断信号（Ctrl+C）")
                if recorder._is_recording:
                    recorder.stop()
                print("👋 程序已退出")
                break
            except Exception as e:
                print(f"❌ 指令处理错误: {e}")
                traceback.print_exc()
                
    except Exception as e:
        print(f"❌ 程序初始化错误: {e}")
        traceback.print_exc()
    finally:
        # 确保退出时释放所有资源
        try:
            if 'recorder' in locals() and recorder._is_recording:
                recorder.stop()
        except:
            pass


if __name__ == '__main__':
    main()