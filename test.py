import sys
import time
import numpy as np
import pyaudio
import pyqtgraph as pg
import os
from PyQt5.QtCore import (
    pyqtSignal,
    QObject,
    Qt,
    QThread,
)
from PyQt5.QtGui import QFont, QFontMetrics
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from queue import Queue, Empty
from funasr import AutoModel

# -------------------------- 环境变量设置（禁用日志） --------------------------
os.environ["TQDM_DISABLE"] = "1"
os.environ["MODELSCOPE_VERBOSITY"] = "ERROR"
os.environ["TRANSFORMERS_VERBOSITY"] = "ERROR"
os.environ["FUNASR_LOG_LEVEL"] = "ERROR"

# -------------------------- 音频参数（与可正常识别代码保持一致） --------------------------
FORMAT = pyaudio.paInt16       # FunASR强制16bit
CHANNELS = 1                   # 单声道
RATE = 16000                   # 16k采样率
CHUNK = 1024                   # 与参考代码一致，每次采集1024帧
WAVEFORM_BUFFER_SIZE = 2048    # 波形显示缓冲区
BUFFER_DURATION = 1.0          # 每1秒处理一次（参考代码核心参数）
BUFFER_SIZE = int(RATE * BUFFER_DURATION * 2)  # 16bit=2字节/样本（计算正确）
SILENCE_THRESHOLD = 0.001      # 降低阈值，避免过滤有效语音
MIN_TEXT_LEN = 1               # 最小有效文本长度


class ModernButton(QPushButton):
    """美化按钮组件"""
    def __init__(self, text: str, primary: bool = True) -> None:
        super().__init__(text)
        self._primary = primary
        self._setup_style()

    def _setup_style(self) -> None:
        primary_style = """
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
            QPushButton:hover { background-color: #0056CC; }
            QPushButton:pressed { 
                background-color: #004999;
                padding: 13px 25px 11px 23px;
            }
            QPushButton:disabled {
                background-color: #E5E5EA;
                color: #8E8E93;
            }
        """
        secondary_style = """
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
            QPushButton:hover { background-color: #6D6D70; }
            QPushButton:pressed { 
                background-color: #48484A;
                padding: 13px 25px 11px 23px;
            }
            QPushButton:disabled {
                background-color: #E5E5EA;
                color: #8E8E93;
            }
        """
        self.setStyleSheet(primary_style if self._primary else secondary_style)


class ChatBubble(QFrame):
    """聊天气泡组件（含说话人ID）"""
    def __init__(
        self,
        text: str,
        speaker_id: str = "1",
        is_temporary: bool = False
    ) -> None:
        super().__init__()
        self._text = text
        self._speaker_id = speaker_id
        self._is_temporary = is_temporary
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.addStretch(1)  # 右对齐（用户语音）

        # 内容容器（说话人+文本）
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(2)

        # 说话人标签
        speaker_label = QLabel(f"（说话人{self._speaker_id}）")
        speaker_label.setStyleSheet("font-size: 10px; color: #8E8E93;")
        content_layout.addWidget(speaker_label)

        # 文本标签
        self.text_label = QLabel(self._text)
        self.text_label.setWordWrap(True)
        self.text_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.text_label.setFont(QFont("微软雅黑", 11))
        content_layout.addWidget(self.text_label)

        # 气泡宽度计算
        fm = QFontMetrics(self.text_label.font())
        text_width = fm.width(self._text)
        min_width = max(60, text_width + 48)  # 48px内边距
        max_width = 450
        content.setFixedWidth(min_width if min_width < max_width else max_width)

        # 气泡样式（临时：浅灰，最终：蓝色）
        bg = "#C7C7CC" if self._is_temporary else "#007AFF"
        content.setStyleSheet(f"""
            QWidget {{
                background-color: {bg};
                color: white;
                border-radius: 18px;
                padding: 10px 14px;
                margin: 2px;
            }}
        """)

        layout.addWidget(content)
        self.setLayout(layout)

    def update_text(self, text: str) -> None:
        """更新气泡文本并调整宽度"""
        self._text = text
        self.text_label.setText(text)
        fm = QFontMetrics(self.text_label.font())
        text_width = fm.width(text)
        min_width = max(60, text_width + 48)
        max_width = 450
        self.text_label.parent().setFixedWidth(min_width if min_width < max_width else max_width)

    def set_complete(self) -> None:
        """临时气泡转最终气泡（改颜色）"""
        if self._is_temporary:
            self._is_temporary = False
            self.text_label.parent().setStyleSheet("""
                QWidget {
                    background-color: #007AFF;
                    color: white;
                    border-radius: 18px;
                    padding: 10px 14px;
                    margin: 2px;
                }
            """)


class ChatDisplay(QScrollArea):
    """聊天显示区域（管理气泡）"""
    def __init__(self) -> None:
        super().__init__()
        self._temp_bubble = None  # 临时识别气泡（实时更新）
        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # 内容容器
        self.container = QWidget()
        self.layout = QVBoxLayout(self.container)
        self.layout.setSpacing(5)
        self.layout.setContentsMargins(10, 10, 10, 10)
        self.layout.addStretch(1)  # 底部拉伸，气泡在上

        self.setWidget(self.container)
        self.setStyleSheet("""
            QScrollArea {
                background: white;
                border: 1px solid #E5E5EA;
                border-radius: 10px;
            }
            QScrollBar:vertical {
                background: #F2F2F7;
                width: 8px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #C7C7CC;
                border-radius: 4px;
                min-height: 20px;
            }
        """)

    def add_system_msg(self, text: str) -> None:
        """添加系统提示（居中显示）"""
        label = QLabel(text)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("""
            QLabel {
                color: #8E8E93;
                font-size: 12px;
                padding: 5px;
            }
        """)
        self.layout.insertWidget(self.layout.count() - 1, label)
        self._scroll_to_bottom()

    def update_temp_msg(self, text: str, speaker_id: str = "1") -> None:
        """更新临时识别气泡（实时显示）"""
        print(f"[UI-临时文本] 说话人{speaker_id}: {text}")
        if len(text.strip()) < MIN_TEXT_LEN:
            print(f"[UI-过滤] 文本长度不足{MIN_TEXT_LEN}，跳过")
            return
        
        if not self._temp_bubble:
            # 新建临时气泡
            self._temp_bubble = ChatBubble(text.strip(), speaker_id, is_temporary=True)
            self.layout.insertWidget(self.layout.count() - 1, self._temp_bubble)
            print(f"[UI-创建] 新临时气泡")
        else:
            # 更新现有气泡文本
            self._temp_bubble.update_text(text.strip())
            print(f"[UI-更新] 现有临时气泡")
        
        self._scroll_to_bottom()

    def complete_temp_msg(self, text: str, speaker_id: str = "1") -> None:
        """临时气泡转最终气泡（停止说话后）"""
        print(f"[UI-最终文本] 说话人{speaker_id}: {text}")
        if self._temp_bubble:
            text = text.strip()
            if len(text) >= MIN_TEXT_LEN:
                # 补全标点
                if text[-1] not in '。，,.;；？！':
                    text += '。'
                    print(f"[UI-补全] 自动添加标点")
                # 更新文本并切换样式
                self._temp_bubble.update_text(text)
                self._temp_bubble.set_complete()
                print(f"[UI-完成] 临时气泡转最终")
            else:
                # 移除无效气泡
                self.layout.removeWidget(self._temp_bubble)
                self._temp_bubble.deleteLater()
                print(f"[UI-移除] 无效气泡")
            
            self._temp_bubble = None
            self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        """自动滚动到底部"""
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class AudioCaptureThread(QThread):
    """音频采集线程（与参考代码逻辑一致）"""
    error_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str)
    waveform_signal = pyqtSignal(np.ndarray)  # 波形数据信号

    def __init__(self, audio_queue: Queue):
        super().__init__()
        self.queue = audio_queue
        self.is_running = False
        self.waveform_buf = np.zeros(WAVEFORM_BUFFER_SIZE)  # 波形缓冲区

    def run(self) -> None:
        self.is_running = True
        p = pyaudio.PyAudio()
        input_device_index = None

        try:
            # 获取默认麦克风（与参考代码一致）
            default_dev_info = p.get_default_input_device_info()
            input_device_index = default_dev_info["index"]
            dev_name = default_dev_info["name"]
            self.status_signal.emit(f"使用麦克风: {dev_name}")
            print(f"[采集-设备] 初始化成功：{dev_name}（索引{input_device_index}）")

            # 打开音频流（参数与参考代码完全一致）
            stream = p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK,
                input_device_index=input_device_index,
                start=False
            )
            print(f"[采集-流] 打开成功：{FORMAT=}, {CHANNELS=}, {RATE=}, {CHUNK=}")

        except Exception as e:
            self.error_signal.emit(f"音频流初始化失败: {str(e)}")
            print(f"[采集-错误] 初始化失败：{str(e)}")
            p.terminate()
            return

        # 启动采集
        stream.start_stream()
        self.status_signal.emit("录音已启动，开始说话...")
        print(f"[采集-启动] 音频流已启动")

        try:
            frame_count = 0
            while self.is_running:
                if stream.is_active():
                    # 读取音频数据（参考代码逻辑：exception_on_overflow=False）
                    audio_data = stream.read(CHUNK, exception_on_overflow=False)
                    frame_count += 1

                    # 每10帧打印一次采集状态（避免刷屏）
                    if frame_count % 10 == 0:
                        data_mean = np.mean(np.abs(np.frombuffer(audio_data, dtype=np.int16)))
                        print(f"[采集-数据] 第{frame_count}帧 | 均值：{data_mean:.2f} | 队列大小：{self.queue.qsize()}")

                    # 放入队列（非阻塞，避免满队列卡死）
                    if not self.queue.full():
                        self.queue.put(audio_data, block=False)
                    else:
                        print(f"[采集-警告] 队列已满（{self.queue.qsize()}/{self.queue.maxsize}），丢弃数据")

                    # 更新波形数据（每2帧更新一次，降低UI负载）
                    if frame_count % 2 == 0:
                        audio_np = np.frombuffer(audio_data, dtype=np.int16)
                        norm_data = audio_np.astype(np.float32) / 32768.0
                        # 滑动更新波形缓冲区
                        shift_len = len(norm_data)
                        self.waveform_buf[:-shift_len] = self.waveform_buf[shift_len:]
                        self.waveform_buf[-shift_len:] = norm_data
                        self.waveform_signal.emit(self.waveform_buf.copy())

                else:
                    self.status_signal.emit("音频流中断，重试...")
                    print(f"[采集-警告] 流中断，重试启动")
                    stream.start_stream()
                    time.sleep(0.1)

                time.sleep(0.001)  # 降低CPU占用

        except Exception as e:
            self.error_signal.emit(f"采集出错: {str(e)}")
            print(f"[采集-错误] 过程异常：{str(e)}")
        finally:
            # 清理资源
            self.is_running = False
            stream.stop_stream()
            stream.close()
            p.terminate()
            self.status_signal.emit("录音已停止")
            print(f"[采集-停止] 线程关闭 | 总计采集{frame_count}帧")

    def stop(self) -> None:
        print(f"[采集-指令] 收到停止信号")
        self.is_running = False
        self.wait(1000)


class AudioProcessThread(QThread):
    """音频处理线程（核心：参考可正常识别代码的逻辑）"""
    temp_result_signal = pyqtSignal(str, str)  # 临时识别结果（文本，说话人ID）
    final_result_signal = pyqtSignal(str, str) # 最终识别结果（文本，说话人ID）
    error_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str)
    model_loaded_signal = pyqtSignal(bool)     # 模型加载完成信号

    def __init__(self, audio_queue: Queue):
        super().__init__()
        self.queue = audio_queue
        self.is_running = False
        self.model = None
        self.speaker_id = "1"  # 默认说话人ID
        self.last_text = ""     # 避免重复发送
        self.audio_buffer = b"" # 音频缓冲区（与参考代码一致）

    def run(self) -> None:
        # 先加载模型
        if not self._load_model():
            print(f"[处理-终止] 模型加载失败，线程关闭")
            return

        self.is_running = True
        self.status_signal.emit("识别服务已就绪，可开始说话")
        print(f"[处理-启动] 线程已启动 | 缓冲区阈值：{BUFFER_SIZE}字节（{BUFFER_DURATION}秒）")

        try:
            while self.is_running or not self.queue.empty():
                # 1. 从队列读取数据到缓冲区（参考代码逻辑）
                while not self.queue.empty() and len(self.audio_buffer) < BUFFER_SIZE:
                    audio_data = self.queue.get(block=False, timeout=0.01)
                    self.audio_buffer += audio_data
                    self.queue.task_done()
                    print(f"[处理-读取] 从队列获取{len(audio_data)}字节 | 缓冲长度：{len(self.audio_buffer)}/{BUFFER_SIZE}")

                # 2. 缓冲区数据足够时，调用模型识别（核心逻辑与参考代码一致）
                if len(self.audio_buffer) >= BUFFER_SIZE:
                    print(f"\n[处理-识别] 开始处理{BUFFER_SIZE}字节音频")
                    self._process_audio_chunk(self.audio_buffer[:BUFFER_SIZE])
                    # 滑动窗口：保留剩余数据
                    self.audio_buffer = self.audio_buffer[BUFFER_SIZE:]
                    print(f"[处理-滑动] 剩余缓冲：{len(self.audio_buffer)}字节")

                # 短暂休眠，降低CPU占用
                time.sleep(0.05)

            # 3. 处理最后剩余的音频（停止时）
            if len(self.audio_buffer) > 0:
                print(f"\n[处理-最后] 处理剩余{len(self.audio_buffer)}字节音频")
                self._process_audio_chunk(self.audio_buffer, is_final=True)

            self.status_signal.emit("识别已完成")
            print(f"[处理-完成] 所有数据处理完毕")

        except Exception as e:
            self.error_signal.emit(f"处理出错: {str(e)}")
            print(f"[处理-错误] 过程异常：{str(e)}")
        finally:
            self.is_running = False
            print(f"[处理-停止] 线程关闭")

    def _load_model(self) -> bool:
        """加载模型（与参考代码路径和参数一致）"""
        self.status_signal.emit("正在初始化识别模型...")
        print(f"[模型-加载] 开始初始化FunASR模型（CPU）")

        try:
            # 模型路径和参数与参考代码完全一致（关键修复）
            self.model = AutoModel(
                model="/home/skyrasp/.cache/modelscope/hub/models/iic/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8404-online",
                vad_model="/home/skyrasp/.cache/modelscope/hub/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
                punc_model="/home/skyrasp/.cache/modelscope/hub/models/iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
                spk_model="/home/skyrasp/.cache/modelscope/hub/models/iic/speech_campplus_sv_zh-cn_16k-common",
                device="cpu",
                disable_update=True,
                disable_log=True,
                verbose=False,
            )
            print(f"[模型-成功] 初始化完成 | 模型类型：{type(self.model)}")
            self.status_signal.emit("模型初始化完成")
            self.model_loaded_signal.emit(True)
            return True

        except Exception as e:
            error_msg = f"模型加载失败: {str(e)}"
            self.error_signal.emit(error_msg)
            self.model_loaded_signal.emit(False)
            print(f"[模型-失败] {error_msg}")
            return False

    def _process_audio_chunk(self, audio_bytes: bytes, is_final: bool = False) -> None:
        """处理单个音频块（核心：参考代码的识别逻辑）"""
        # 1. 转换格式：16bit int → float32（归一化）
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
        print(f"[音频-信息] 原始数据：{audio_np.dtype} | 形状：{audio_np.shape} | 均值：{np.mean(np.abs(audio_np)):.2f}")

        # 2. 过滤全零数据（静音或麦克风问题）
        if np.all(audio_np == 0):
            print(f"[音频-过滤] 全零数据，跳过")
            return

        # 3. 归一化到[-1, 1]（与参考代码一致）
        audio_np = audio_np.astype(np.float32) / 32768.0
        print(f"[音频-归一化] 范围：{np.min(audio_np):.4f} ~ {np.max(audio_np):.4f}")

        # 4. 调用模型识别（参数与参考代码完全一致，关键修复）
        try:
            print(f"[识别-调用] 调用FunASR.generate()")
            result = self.model.generate(
                input=audio_np,          # 参考代码：直接传np数组（非列表）
                batch_size_s=BUFFER_DURATION,  # 与缓冲区时长匹配
                hotword='',
                vad_filter=True          # 启用VAD（参考代码逻辑）
                # 关键：移除cache参数，避免流式缓存兼容问题
            )
            print(f"[识别-结果] 原始返回：{result} | 类型：{type(result)}")

        except Exception as e:
            self.error_signal.emit(f"识别调用失败: {str(e)}")
            print(f"[识别-错误] 调用异常：{str(e)}")
            return

        # 5. 解析结果（与参考代码一致：取列表第一个元素的text）
        current_text = ""
        if isinstance(result, list) and len(result) > 0:
            current_text = result[0].get('text', '').strip()
            print(f"[识别-解析] 提取文本：'{current_text}'")
        else:
            print(f"[识别-警告] 结果格式异常，跳过")
            return

        # 6. 过滤无效文本和重复文本
        if len(current_text) < MIN_TEXT_LEN:
            print(f"[识别-过滤] 文本长度不足，跳过")
            return
        if current_text == self.last_text:
            print(f"[识别-过滤] 与上次文本重复，跳过")
            return

        # 7. 发送信号到UI
        self.last_text = current_text
        if is_final:
            self.final_result_signal.emit(current_text, self.speaker_id)
            print(f"[信号-发送] 最终文本：{current_text}")
        else:
            self.temp_result_signal.emit(current_text, self.speaker_id)
            print(f"[信号-发送] 临时文本：{current_text}")

    def stop(self) -> None:
        print(f"[处理-指令] 收到停止信号")
        self.is_running = False
        self.wait(1000)


class SpeechRecognitionApp(QWidget):
    """主应用窗口（整合所有组件）"""
    def __init__(self) -> None:
        super().__init__()
        self._audio_queue = Queue(maxsize=50)  # 队列容量（参考代码逻辑）
        self._init_workers()
        self._init_ui()
        self._connect_signals()
        print(f"[APP-初始化] 主窗口初始化完成")

    def _init_workers(self) -> None:
        """初始化采集和处理线程"""
        self.capture_thread = AudioCaptureThread(self._audio_queue)
        self.process_thread = AudioProcessThread(self._audio_queue)
        print(f"[APP-线程] 采集/处理线程初始化完成")

    def _init_ui(self) -> None:
        """初始化UI布局"""
        self.setWindowTitle("门诊医患对话采集（FunASR）")
        self.setGeometry(200, 200, 800, 700)
        self.setStyleSheet("QWidget { background: white; font-family: 微软雅黑; }")

        # 主布局
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)

        # 1. 标题
        title = QLabel("门诊医患对话数据采集")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("""
            QLabel {
                font-size: 20px;
                font-weight: 600;
                color: #1D1D1F;
                padding: 15px;
            }
        """)
        main_layout.addWidget(title)

        # 2. 波形显示区
        self.waveform_widget = pg.PlotWidget()
        self._setup_waveform()
        main_layout.addWidget(self.waveform_widget)

        # 3. 聊天显示区
        self.chat_display = ChatDisplay()
        main_layout.addWidget(self.chat_display)

        # 4. 状态提示
        self.status_label = QLabel("准备就绪")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("""
            QLabel {
                color: #8E8E93;
                font-size: 12px;
                padding: 5px;
            }
        """)
        main_layout.addWidget(self.status_label)

        # 5. 控制按钮
        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)

        self.start_btn = ModernButton("开始录音", primary=True)
        self.stop_btn = ModernButton("停止录音", primary=False)
        self.stop_btn.setEnabled(False)

        btn_layout.addWidget(self.start_btn)
        btn_layout.addSpacing(15)
        btn_layout.addWidget(self.stop_btn)
        btn_layout.addStretch(1)
        main_layout.addLayout(btn_layout)

        # 初始化波形数据
        self.waveform_line = self.waveform_widget.plot(
            np.zeros(WAVEFORM_BUFFER_SIZE),
            pen=pg.mkPen('#007AFF', width=1.5)
        )

    def _setup_waveform(self) -> None:
        """配置波形图样式"""
        self.waveform_widget.setBackground('white')
        self.waveform_widget.setYRange(-1, 1)  # 归一化数据范围
        self.waveform_widget.setFixedHeight(80)

        # 隐藏坐标轴和按钮
        plot_item = self.waveform_widget.getPlotItem()
        plot_item.hideAxis('left')
        plot_item.hideAxis('bottom')
        plot_item.hideButtons()
        plot_item.setMenuEnabled(False)

        self.waveform_widget.setMouseEnabled(x=False, y=False)
        self.waveform_widget.setStyleSheet("""
            QWidget {
                border: 1px solid #E5E5EA;
                border-radius: 8px;
            }
        """)

    def _connect_signals(self) -> None:
        """连接所有信号与槽函数"""
        # 按钮信号
        self.start_btn.clicked.connect(self._start)
        self.stop_btn.clicked.connect(self._stop)

        # 采集线程信号
        self.capture_thread.error_signal.connect(self._on_error)
        self.capture_thread.status_signal.connect(self._update_status)
        self.capture_thread.waveform_signal.connect(self._update_waveform)

        # 处理线程信号
        self.process_thread.temp_result_signal.connect(self._on_temp_result)
        self.process_thread.final_result_signal.connect(self._on_final_result)
        self.process_thread.error_signal.connect(self._on_error)
        self.process_thread.status_signal.connect(self._update_status)
        self.process_thread.model_loaded_signal.connect(self._on_model_loaded)

        print(f"[APP-信号] 所有信号连接完成")

    def _start(self) -> None:
        """启动流程：先加载模型，再启动采集"""
        print(f"\n[APP-指令] 点击「开始录音」")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.chat_display.add_system_msg("开始识别：正在加载模型...")
        
        # 启动处理线程（先加载模型）
        self.process_thread.start()

    def _stop(self) -> None:
        """停止流程：停止采集和处理，完成最后气泡"""
        print(f"\n[APP-指令] 点击「停止录音」")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
        # 停止线程
        self.capture_thread.stop()
        self.process_thread.stop()
        
        # 完成最后一个临时气泡
        self.chat_display.complete_temp_msg(self.process_thread.last_text)
        self.chat_display.add_system_msg("识别已停止")

    def _update_waveform(self, data: np.ndarray) -> None:
        """更新波形图显示"""
        self.waveform_line.setData(data)

    def _on_temp_result(self, text: str, speaker_id: str) -> None:
        """处理临时识别结果（更新气泡）"""
        self.chat_display.update_temp_msg(text, speaker_id)

    def _on_final_result(self, text: str, speaker_id: str) -> None:
        """处理最终识别结果（完成气泡）"""
        self.chat_display.complete_temp_msg(text, speaker_id)

    def _update_status(self, msg: str) -> None:
        """更新状态栏"""
        print(f"[APP-状态] {msg}")
        self.status_label.setText(msg)

    def _on_model_loaded(self, success: bool) -> None:
        """模型加载完成后启动采集线程（避免队列提前塞满）"""
        if success:
            self.capture_thread.start()
            self.chat_display.add_system_msg("模型加载完成，开始监听语音...")
            print(f"[APP-触发] 模型加载成功，启动采集线程")
        else:
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.chat_display.add_system_msg("模型加载失败，请重试")
            print(f"[APP-触发] 模型加载失败，恢复按钮")

    def _on_error(self, msg: str) -> None:
        """处理错误信息"""
        print(f"[APP-错误] {msg}")
        self.chat_display.add_system_msg(f"错误：{msg}")
        self.status_label.setText(f"错误：{msg}")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def closeEvent(self, event) -> None:
        """窗口关闭时清理资源"""
        print(f"\n[APP-退出] 窗口关闭，停止所有线程")
        self._stop()
        event.accept()


def main() -> None:
    """程序入口"""
    print(f"[主程序-启动] 门诊医患对话采集程序")
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # 统一跨平台样式
    window = SpeechRecognitionApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
