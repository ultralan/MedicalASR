import sys
import threading
import time
import json
import datetime
import traceback
import os

import numpy as np
import pyaudio
from xfyunsdkspeech.rtasr_client import RtasrClient, RtasrCallback
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# API配置
APP_ID = os.getenv('APP_ID')
API_KEY = os.getenv('API_KEY')

# 音频参数
CHUNK_SIZE = 1280
AUDIO_FORMAT = pyaudio.paInt16
CHANNELS = 1
SAMPLE_RATE = 16000
AUDIO_SEND_INTERVAL = 0.04


class AsrDebugListener(RtasrCallback):
    """调试用的ASR回调处理器，打印所有API返回结果"""
    def __init__(self):
        super().__init__()
        self._current_role = 1
        print("初始化ASR回调处理器")

    def chunk(self, chunk: str, **kwargs):
        """处理API返回的chunk数据"""
        try:
            data = json.loads(chunk)
            print(f"\n[{datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}] 收到API响应:")
            
            # 处理错误信息
            if "code" in data and data["code"] != 0:
                print(f"❌ 错误: {data.get('message', '未知错误')} (代码: {data['code']})")
                return
            
            # 处理会话开始
            if "ls" in data and data["ls"] is True:
                print("✅ 会话开始")
                self._current_role = 1
                return
            
            # 处理识别结果
            if "cn" in data and "st" in data["cn"]:
                result_type = data["cn"]["st"]["type"]
                full_text = ""
                role_ids = []
                
                # 提取文本内容
                if "rt" in data["cn"]["st"]:
                    for rt_item in data["cn"]["st"]["rt"]:
                        if "ws" in rt_item:
                            for ws_item in rt_item["ws"]:
                                if "cw" in ws_item:
                                    for cw_item in ws_item["cw"]:
                                        word = cw_item.get("w", "").strip()
                                        if word:
                                            full_text += word
                                        if "rl" in cw_item:
                                            role_ids.append(int(cw_item["rl"]))
                
                # 处理角色信息
                for rl in role_ids:
                    if rl != 0:
                        self._current_role = rl
                        break
                
                # 打印不同类型的结果
                if result_type == "1":  # 中间结果
                    print(f"🔄 中间结果 (说话人{self._current_role}): {full_text}")
                elif result_type == "0":  # 最终结果
                    print(f"📌 最终结果 (说话人{self._current_role}): {full_text}")
                elif result_type == "2":  # 会话结束
                    print("✅ 会话结束")
            
        except Exception as e:
            print(f"处理响应出错: {e}")
            traceback.print_exc()


class AudioDebugRecorder:
    """调试用的音频录制器，负责采集并发送音频到API"""
    def __init__(self):
        self.reset()

    def reset(self):
        """重置录音器状态，准备重新开始"""
        self._is_recording = False
        self._pyaudio = None
        self._stream = None
        self._client = None
        self._listener = None
        self._thread = None
        self._result_thread = None
        self._stop_event = threading.Event()

    def start(self):
        """开始录音并发送到API"""
        # 如果正在录音则返回
        if self._is_recording:
            print("📝 已经在录音中")
            return True

        try:
            # 验证API配置
            if not APP_ID or not API_KEY:
                raise ValueError("请在.env文件中配置APP_ID和API_KEY")

            # 初始化ASR客户端
            self._listener = AsrDebugListener()
            self._client = RtasrClient(
                app_id=APP_ID,
                api_key=API_KEY,
                role_type=2,  # 多角色识别
                pd="medical",  # 医疗领域
                vad_mdn=1000,  # 语音端点检测参数
                lang="cn"
            )
            self._client.callback = self._listener

            # 初始化音频设备
            self._pyaudio = pyaudio.PyAudio()
            self._stream = self._pyaudio.open(
                format=AUDIO_FORMAT,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )

            # 启动录音和处理线程
            self._is_recording = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._record_loop, daemon=True)
            self._thread.start()
            self._result_thread = threading.Thread(target=self._process_results, daemon=True)
            self._result_thread.start()

            # 打印设备信息
            device_info = self._pyaudio.get_default_input_device_info()
            print(f"🎤 开始录音 (设备: {device_info.get('name', '未知设备')})")
            print("提示: 输入 'stop' 停止录音, 'start' 重新开始, 'exit' 退出程序")
            return True

        except Exception as e:
            print(f"启动失败: {e}")
            self.stop()
            return False

    def _record_loop(self):
        """音频采集循环"""
        try:
            while self._is_recording and not self._stop_event.is_set():
                if self._stream and self._stream.is_active():
                    # 读取音频数据
                    data = self._stream.read(CHUNK_SIZE, exception_on_overflow=False)
                    # 发送音频数据到API
                    self._client.send(data)
                    time.sleep(AUDIO_SEND_INTERVAL)
                else:
                    break
        except Exception as e:
            print(f"录音循环错误: {e}")
            traceback.print_exc()

    def _process_results(self):
        """处理API返回结果"""
        if not self._client:
            return
        try:
            for result in self._client.stream(self._stream):
                if not self._is_recording or self._stop_event.is_set():
                    break
                if result:
                    self._listener.chunk(result)
        except Exception as e:
            print(f"结果处理错误: {e}")
            traceback.print_exc()

    def stop(self):
        """停止录音并清理资源"""
        if not self._is_recording:  # 避免重复停止
            print("⏹️ 没有在录音中")
            return
            
        print("\n正在停止录音...")
        self._is_recording = False
        self._stop_event.set()

        # 发送结束信号
        try:
            if self._client and hasattr(self._client, 'send'):
                self._client.send(json.dumps({"end": True}).encode('utf-8'))
        except Exception as e:
            print(f"发送结束信号失败: {e}")

        # 等待线程结束
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._result_thread and self._result_thread.is_alive():
            self._result_thread.join(timeout=2.0)

        # 清理音频资源
        if self._stream:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception as e:
                print(f"关闭音频流失败: {e}")
        if self._pyaudio:
            try:
                self._pyaudio.terminate()
            except Exception as e:
                print(f"终止音频设备失败: {e}")

        print("录音已停止，资源已清理")
        print("提示: 输入 'start' 重新开始录音, 'exit' 退出程序")

    @property
    def is_recording(self):
        """返回当前是否在录音状态"""
        return self._is_recording


def input_monitor(recorder, exit_event):
    """监控用户输入，处理start/stop/exit命令"""
    while not exit_event.is_set():
        try:
            user_input = input().strip().lower()
            if user_input == 'stop':
                recorder.stop()
            elif user_input == 'start':
                recorder.start()
            elif user_input == 'exit':
                print("准备退出程序...")
                if recorder.is_recording:
                    recorder.stop()
                exit_event.set()
                break
            elif user_input:
                print("未知命令，请使用: 'start' 开始录音, 'stop' 停止录音, 'exit' 退出程序")
        except Exception as e:
            print(f"输入处理错误: {e}")
            continue


def main():
    print("===== 语音识别API调试工具 =====")
    print("支持多次录音功能，输入命令控制:")
    print("- 'start' 开始录音")
    print("- 'stop' 停止录音")
    print("- 'exit' 退出程序")
    
    recorder = AudioDebugRecorder()
    exit_event = threading.Event()
    
    try:
        # 启动输入监控线程
        input_thread = threading.Thread(target=input_monitor, args=(recorder, exit_event), daemon=True)
        input_thread.start()
        
        # 等待退出信号
        while not exit_event.is_set():
            time.sleep(0.5)
            
        print("程序已退出")
    except KeyboardInterrupt:
        print("\n收到中断信号，正在退出...")
        if recorder.is_recording:
            recorder.stop()
        exit_event.set()
        print("程序已退出")
    except Exception as e:
        print(f"程序异常: {e}")
        traceback.print_exc()
        if recorder.is_recording:
            recorder.stop()
        exit_event.set()


if __name__ == "__main__":
    main()
