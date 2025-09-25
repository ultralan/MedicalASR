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
        
        self._init_ui()
        self._connect_signals()
        self._setup_waveform()
        
        # 启动时加载会话列表
        self._populate_session_list()

    def _init_ui(self) -> None:
        self.setWindowTitle("门诊医患对话数据采集（集成会话管理）")
        self.setGeometry(100, 100, 1000, 700) # 窗口加宽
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

        # --- 右侧栏：识别界面 (基本是原来的UI) ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 20, 10, 20)
        right_layout.setSpacing(15)

        top_layout = QHBoxLayout()
        title = QLabel("门诊医患对话数据采集"); title.setStyleSheet("font-size: 20px; font-weight: 600; color: #1D1D1F;")
        top_layout.addWidget(title); top_layout.addStretch(1)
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
        splitter.setSizes([250, 750]) # 设置初始宽度比例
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
        self._signals.new_message_signal.connect(self._add_conversation_record) # 关键连接
        
        # 会话管理UI信号
        self._new_session_btn.clicked.connect(self._create_new_session)
        self._delete_session_btn.clicked.connect(self._delete_selected_session)
        self._session_list_widget.currentItemChanged.connect(self._on_session_selection_changed)

        # 核心功能按钮信号
        self._start_btn.clicked.connect(self._start_recognition)
        self._stop_btn.clicked.connect(self._stop_recognition)
        self._export_btn.clicked.connect(self._export_conversation)

    # --- 新增和修改的会话管理逻辑 ---

    def _populate_session_list(self) -> None:
        """从文件加载会话并填充到UI列表中"""
        self._session_list_widget.blockSignals(True) # 避免刷新时触发 selectionChanged
        self._session_list_widget.clear()
        sessions = self.session_manager.list_sessions()
        for session in sessions:
            # 显示的文本是创建日期，实际ID存在数据中
            item = QListWidgetItem(f"创建于: {session['created_at']}")
            item.setData(Qt.UserRole, session['session_id']) # 关键：将ID存起来
            self._session_list_widget.addItem(item)
        self._session_list_widget.blockSignals(False)

    def _create_new_session(self) -> None:
        """处理新建会话按钮点击"""
        new_session = self.session_manager.create_session()
        self._populate_session_list()
        # 自动选中新建的会话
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
            # 清理界面
            self._chat_display.clear()
            self._current_session_id = None
            self._update_control_buttons_state()

    def _on_session_selection_changed(self, current_item: QListWidgetItem) -> None:
        """当列表选择项变化时，加载会话内容"""
        if self._stop_btn.isEnabled(): self._stop_recognition() # 如果正在录音，先停止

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
                # 简单解析角色ID
                role_text = record.get("role", "系统")
                role_id = 0
                if "说话人" in role_text:
                    try: role_id = int(role_text.replace("说话人", ""))
                    except: pass
                
                # 在UI上显示历史消息
                if "===" in record.get("text", ""):
                     self._chat_display.add_system_message(f"[{record.get('timestamp')}] {record.get('text')}")
                else:
                    self._chat_display.add_message(record.get("text", ""), role_id)
        
        self._update_control_buttons_state()
        self._status_label.setText(f"已加载会话: {session_id}")

    def _update_control_buttons_state(self) -> None:
        """根据当前状态更新右侧按钮的可用性"""
        is_session_selected = self._current_session_id is not None
        is_recording = self._recorder._is_recording # 使用更可靠的状态判断

        self._start_btn.setEnabled(is_session_selected and not is_recording)
        self._stop_btn.setEnabled(is_session_selected and is_recording)
        self._export_btn.setEnabled(is_session_selected and not is_recording)
        self._delete_session_btn.setEnabled(is_session_selected and not is_recording)
        
        # 确保 "停止" 按钮状态与录音状态严格同步
        if self._stop_btn.isEnabled() != is_recording:
             self._stop_btn.setEnabled(is_recording)

    # --- 核心识别逻辑 ---
    def _initialize_session(self) -> bool:
        try:
            if not APP_ID or not API_KEY: raise ValueError(".env 文件中 APP_ID 或 API_KEY 未配置")
            self._listener = AsrListener(self._signals)
            self._client = RtasrClient(app_id=APP_ID, api_key=API_KEY, role_type=2, pd="medical", vad_mdn=1000, lang="cn")
            self._client.callback = self._listener
            return True
        except Exception as e:
            self._update_status(f"初始化失败: {e}"); traceback.print_exc()
            return False

    def _start_recognition(self) -> None:
        if not self._current_session_id:
            self._update_status("错误：没有选中的会话")
            return
        if not self._initialize_session(): return
        
        success, message = self._recorder.start(self._client, self._listener)
        self._update_control_buttons_state() # 更新所有按钮状态
        self._update_status(message if success else f"启动失败: {message}")

    def _stop_recognition(self) -> None:
        self._recorder.stop()
        self._client = None; self._listener = None
        self._update_control_buttons_state() # 更新所有按钮状态
        self._update_status("已停止")

    def _add_conversation_record(self, text: str, role_id: int, timestamp: str) -> None:
        """【关键修改】将记录实时保存到JSON文件"""
        if not self._current_session_id: return # 安全检查

        role_name = "系统" if role_id == 0 else f"说话人{role_id}"
        
        record = {
            "timestamp": timestamp,
            "role": role_name,
            "text": text
        }
        
        # 调用SessionManager实时写入文件
        self.session_manager.add_record_to_session(self._current_session_id, record)
        print(f"记录已保存到 {self._current_session_id}: {timestamp} | {role_name} | {text}")

    def _export_conversation(self) -> None:
        """【功能修改】导出当前选中的会话为TXT文件"""
        if not self._current_session_id:
            QMessageBox.warning(self, "提示", "请先选择一个要导出的会話。"); return
        
        session_data = self.session_manager.load_session(self._current_session_id)
        if not session_data or not session_data.get("records"):
            QMessageBox.information(self, "提示", "当前会话没有记录可导出。"); return

        default_filename = f"{self._current_session_id}.txt"
        file_path, _ = QFileDialog.getSaveFileName(self, "导出当前会话", default_filename, "Text Files (*.txt);;All Files (*)")
        if not file_path: return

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
    def _on_recognition_start(self, _: dict) -> None: self._chat_display.add_system_message("开始识别...")
    def _on_result_change(self, text: str, role_id: int) -> None: self._chat_display.update_temp_message(text, role_id)
    def _on_sentence_end(self, text: str, role_id: int) -> None: self._chat_display.complete_temp_message(text)
    
    # ------------------- BUG FIX START -------------------
    def _on_recognition_complete(self, _: dict) -> None:
        """
        【BUG修复】
        当识别完成后，此方法被调用。
        之前的错误行为是可能在此处调用了 sys.exit() 或 QApplication.quit()，导致整个程序退出。
        正确的行为是：只调用 _stop_recognition() 来停止录音并更新UI状态，
        让应用程序继续运行，以便用户可以开始新的录音或导出数据。
        """
        self._chat_display.add_system_message("识别完成")
        self._stop_recognition() 
        # 确保这里没有 sys.exit() 或 QApplication.instance().quit() 等退出命令
    # -------------------- BUG FIX END --------------------
        
    def _on_recognition_error(self, response: dict) -> None:
        self._chat_display.add_system_message(f"识别失败: {response.get('message', '未知错误')}")
        self._stop_recognition()
        
    def _update_status(self, message: str) -> None: self._status_label.setText(message)
    def _update_waveform(self, data: np.ndarray) -> None: self._waveform_line.setData(data)
    
    def closeEvent(self, event) -> None:
        # 确保在关闭窗口时，任何正在进行的录音都被妥善停止
        if self._recorder._is_recording:
            self._stop_recognition()
        event.accept()