import os
import json
import socket
import http.server
import socketserver
import html
from urllib.parse import urlparse, unquote, parse_qs

# 配置参数 - 修改为共享records目录
BASE_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")  # 会话存储目录
PORT = 8080  # 服务端口
INFO_FILE = "server_info.json"  # 服务器信息文件

class FileServerHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        # 确保共享目录存在
        os.makedirs(BASE_DIRECTORY, exist_ok=True)
        super().__init__(*args, directory=BASE_DIRECTORY,** kwargs)
    
    def list_directory(self, path):
        """生成目录列表的HTML页面"""
        try:
            file_list = os.listdir(path)
        except OSError as e:
            self.send_error(http.server.HTTPStatus.NOT_FOUND, f"没有权限访问该目录: {str(e)}")
            return None
        
        # 排序：文件夹在前，文件在后，都按名称排序
        file_list.sort(key=lambda x: (not os.path.isdir(os.path.join(path, x)), x.lower()))
        
        # 构建HTML内容
        html_content = []
        html_content.append("<!DOCTYPE HTML>")
        html_content.append("<html lang='zh-CN'>")
        html_content.append("<head>")
        html_content.append("<meta charset='utf-8'>")
        html_content.append("<meta name='viewport' content='width=device-width, initial-scale=1.0'>")
        html_content.append("<title>局域网会话记录共享 - %s</title>" % html.escape(os.path.basename(path)))
        html_content.append("<style>")
        html_content.append("""
            * { box-sizing: border-box; }
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                max-width: 1200px; 
                margin: 0 auto; 
                padding: 20px; 
                background-color: #f8f9fa; 
                color: #333;
            }
            h1 { 
                color: #2c3e50; 
                border-bottom: 3px solid #3498db; 
                padding-bottom: 10px; 
                margin-bottom: 20px;
            }
            .path-display { 
                margin: 15px 0; 
                padding: 12px; 
                background-color: #e8f4f8; 
                border-radius: 6px; 
                font-family: monospace;
                overflow-x: auto;
            }
            .back-link { 
                margin-bottom: 15px; 
                display: inline-block;
            }
            .back-link a { 
                text-decoration: none; 
                color: #2980b9;
                font-weight: 500;
                padding: 5px 10px;
                border-radius: 4px;
                background-color: #e3f2fd;
            }
            .back-link a:hover { 
                background-color: #bbdefb;
            }
            .file-list { 
                list-style: none; 
                padding: 0; 
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(250px, 1fr));
                gap: 15px;
            }
            .file-item { 
                background-color: white; 
                border-radius: 8px; 
                padding: 15px; 
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                transition: transform 0.2s, box-shadow 0.2s;
            }
            .file-item:hover { 
                transform: translateY(-3px);
                box-shadow: 0 4px 8px rgba(0,0,0,0.15);
            }
            .file-item a { 
                text-decoration: none; 
                color: #34495e;
                display: flex;
                align-items: center;
                gap: 10px;
            }
            .file-item a:hover { 
                color: #3498db;
            }
            .folder-icon { color: #f39c12; font-size: 1.5em; }
            .file-icon { color: #7f8c8d; font-size: 1.5em; }
            .txt-icon { color: #27ae60; font-size: 1.5em; }
            .file-name { 
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                flex-grow: 1;
            }
            .file-actions {
                margin-left: 10px;
            }
            .download-btn {
                display: inline-block;
                padding: 4px 8px;
                background-color: #3498db;
                color: white;
                border-radius: 4px;
                text-decoration: none;
                font-size: 0.8em;
                margin-left: 5px;
            }
            .download-btn:hover {
                background-color: #2980b9;
                color: white;
            }
            .txt-content {
                margin: 20px 0;
                padding: 20px;
                background-color: white;
                border-radius: 8px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                white-space: pre-wrap;
                word-wrap: break-word;
                font-family: 'Consolas', 'Monaco', monospace;
                line-height: 1.6;
            }
            footer { 
                margin-top: 40px; 
                text-align: center; 
                color: #7f8c8d; 
                font-size: 0.9em; 
                padding-top: 20px;
                border-top: 1px solid #e1e4e8;
            }
            @media (max-width: 600px) {
                .file-list {
                    grid-template-columns: 1fr;
                }
                body {
                    padding: 10px;
                }
            }
        """)
        html_content.append("</style>")
        html_content.append("</head>")
        html_content.append("<body>")
        html_content.append("<h1>📂 局域网文件共享</h1>")
        
        # 当前路径显示
        display_path = path.replace(BASE_DIRECTORY, "")
        if not display_path:
            display_path = "/"
        html_content.append(f"<div class='path-display'>当前路径: {html.escape(display_path)}</div>")
        
        # 返回上级目录链接
        if path != BASE_DIRECTORY:
            parent_dir = os.path.dirname(path)
            rel_parent = os.path.relpath(parent_dir, BASE_DIRECTORY)
            if rel_parent == ".":
                rel_parent = ""
            html_content.append(f"<div class='back-link'><a href='/{rel_parent}'>← 返回上级目录</a></div>")
        
        html_content.append("<ul class='file-list'>")
        
        for name in file_list:
            fullname = os.path.join(path, name)
            displayname = linkname = name
            
            # 如果是目录，添加斜杠标识
            if os.path.isdir(fullname):
                displayname = name + "/"
                linkname = name + "/"
            
            # 处理特殊字符
            linkname = html.escape(linkname)
            displayname = html.escape(displayname)
            
            # 构建链接路径
            current_relpath = os.path.relpath(path, BASE_DIRECTORY)
            href = os.path.join(current_relpath, linkname).replace(os.sep, '/')
            if href.startswith('/'):
                href = href[1:]
            
            # 检查是否为TXT文件
            is_txt = name.lower().endswith('.txt')
            
            # 添加图标和链接，所有文件都添加下载按钮
            if os.path.isdir(fullname):
                html_content.append(f"""
                    <li class='file-item'>
                        <a href='/{href}'>
                            <span class='folder-icon'>📁</span>
                            <span class='file-name'>{displayname}</span>
                        </a>
                    </li>
                """)
            else:
                # 为所有文件添加下载按钮
                download_href = f"/{href}?download=1"
                if is_txt:
                    html_content.append(f"""
                        <li class='file-item'>
                            <a href='/{href}'>
                                <span class='txt-icon'>📄</span>
                                <span class='file-name'>{displayname}</span>
                            </a>
                            <a href='{download_href}' class='download-btn'>下载</a>
                        </li>
                    """)
                else:
                    html_content.append(f"""
                        <li class='file-item'>
                            <a href='{download_href}'>
                                <span class='file-icon'>📄</span>
                                <span class='file-name'>{displayname}</span>
                            </a>
                            <a href='{download_href}' class='download-btn'>下载</a>
                        </li>
                    """)
        
        html_content.append("</ul>")
        html_content.append("<footer>局域网会话记录共享服务</footer>")
        html_content.append("</body>")
        html_content.append("</html>")
        
        # 发送响应
        encoded = '\n'.join(html_content).encode('utf-8', 'surrogateescape')
        self.send_response(http.server.HTTPStatus.OK)
        self.send_header("Content-type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        return self.wfile.write(encoded)

    def send_head(self):
        """重写发送头方法，处理所有文件的下载功能"""
        path = self.translate_path(self.path)
        parsed_path = urlparse(self.path)
        query_params = parse_qs(parsed_path.query)
        
        # 检查是否是下载请求
        is_download = 'download' in query_params and query_params['download'][0] == '1'
        
        # # 如果是目录，使用默认处理
        # if os.path.isdir(path):
        #     return super().send_head()
        
        # 处理下载请求
        if is_download:
            try:
                with open(path, 'rb') as f:
                    self.send_response(http.server.HTTPStatus.OK)
                    self.send_header("Content-type", "application/octet-stream")
                    
                    # 处理文件名编码，确保特殊字符正确
                    filename = os.path.basename(path)
                    self.send_header("Content-Disposition", 
                                    f"attachment; filename*=UTF-8''{html.escape(filename)}")
                    
                    fs = os.fstat(f.fileno())
                    self.send_header("Content-Length", str(fs[6]))
                    self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                    self.end_headers()
                    return f
            except IOError as e:
                self.send_error(http.server.HTTPStatus.NOT_FOUND, f"文件未找到: {str(e)}")
                return None
        
        # 处理TXT文件预览
        if path.endswith('.txt') and os.path.isfile(path):
            try:
                # 尝试以UTF-8编码读取
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # 构建HTML页面显示TXT内容
                html_content = []
                html_content.append("<!DOCTYPE HTML>")
                html_content.append("<html lang='zh-CN'>")
                html_content.append("<head>")
                html_content.append("<meta charset='utf-8'>")
                html_content.append("<meta name='viewport' content='width=device-width, initial-scale=1.0'>")
                html_content.append(f"<title>{html.escape(os.path.basename(path))} - 预览</title>")
                html_content.append("<style>")
                html_content.append("""
                    body { 
                        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                        max-width: 1200px; 
                        margin: 0 auto; 
                        padding: 20px; 
                        background-color: #f8f9fa; 
                    }
                    .header {
                        margin-bottom: 20px;
                        padding-bottom: 10px;
                        border-bottom: 1px solid #e1e4e8;
                    }
                    .back-link {
                        color: #2980b9;
                        text-decoration: none;
                        margin-bottom: 10px;
                        display: inline-block;
                    }
                    .back-link:hover {
                        text-decoration: underline;
                    }
                    .file-name {
                        color: #2c3e50;
                        margin: 10px 0;
                    }
                    .actions {
                        margin: 15px 0;
                    }
                    .download-btn {
                        display: inline-block;
                        padding: 8px 16px;
                        background-color: #3498db;
                        color: white;
                        border-radius: 4px;
                        text-decoration: none;
                    }
                    .download-btn:hover {
                        background-color: #2980b9;
                    }
                    .txt-content {
                        background-color: white;
                        padding: 20px;
                        border-radius: 8px;
                        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                        white-space: pre-wrap;
                        word-wrap: break-word;
                        font-family: 'Consolas', 'Monaco', monospace;
                        line-height: 1.6;
                    }
                """)
                html_content.append("</style>")
                html_content.append("</head>")
                html_content.append("<body>")
                html_content.append("<div class='header'>")
                html_content.append(f"<a href='{parsed_path.path.rsplit('/', 1)[0] or '/'}'>← 返回列表</a>")
                html_content.append(f"<h1 class='file-name'>{html.escape(os.path.basename(path))}</h1>")
                html_content.append("</div>")
                html_content.append("<div class='actions'>")
                html_content.append(f"<a href='{self.path}?download=1' class='download-btn'>下载文件</a>")
                html_content.append("</div>")
                html_content.append("<div class='txt-content'>")
                html_content.append(html.escape(content))  # 转义HTML特殊字符
                html_content.append("</div>")
                html_content.append("</body>")
                html_content.append("</html>")
                
                encoded = '\n'.join(html_content).encode('utf-8')
                self.send_response(http.server.HTTPStatus.OK)
                self.send_header("Content-type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                return self.wfile.write(encoded)
                
            except UnicodeDecodeError:
                # 如果UTF-8解码失败，提供下载选项
                self.send_error(http.server.HTTPStatus.BAD_REQUEST, "无法预览此TXT文件，建议下载查看")
                return None
            except IOError as e:
                self.send_error(http.server.HTTPStatus.NOT_FOUND, f"文件未找到: {str(e)}")
                return None
        
        # 对于非TXT文件且不是下载请求，提供下载选项
        try:
            # 构建下载页面
            html_content = []
            html_content.append("<!DOCTYPE HTML>")
            html_content.append("<html lang='zh-CN'>")
            html_content.append("<head>")
            html_content.append("<meta charset='utf-8'>")
            html_content.append("<meta name='viewport' content='width=device-width, initial-scale=1.0'>")
            html_content.append(f"<title>{html.escape(os.path.basename(path))} - 下载</title>")
            html_content.append("<style>")
            html_content.append("""
                body { 
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                    max-width: 800px; 
                    margin: 0 auto; 
                    padding: 20px; 
                    background-color: #f8f9fa; 
                }
                .container {
                    text-align: center;
                    padding: 40px;
                    background-color: white;
                    border-radius: 8px;
                    box-shadow: 0 2px 5px rgba(0,0,0,0.1);
                    margin-top: 50px;
                }
                .file-icon {
                    font-size: 4em;
                    margin-bottom: 20px;
                    color: #7f8c8d;
                }
                .file-name {
                    color: #2c3e50;
                    margin-bottom: 30px;
                }
                .download-btn {
                    display: inline-block;
                    padding: 10px 20px;
                    background-color: #3498db;
                    color: white;
                    border-radius: 4px;
                    text-decoration: none;
                    font-size: 1.1em;
                }
                .download-btn:hover {
                    background-color: #2980b9;
                }
                .back-link {
                    display: block;
                    margin-top: 20px;
                    color: #2980b9;
                    text-decoration: none;
                }
                .back-link:hover {
                    text-decoration: underline;
                }
            """)
            html_content.append("</style>")
            html_content.append("</head>")
            html_content.append("<body>")
            html_content.append("<div class='container'>")
            html_content.append("<div class='file-icon'>📄</div>")
            html_content.append(f"<h1 class='file-name'>{html.escape(os.path.basename(path))}</h1>")
            html_content.append(f"<a href='{self.path}?download=1' class='download-btn'>下载文件</a>")
            html_content.append(f"<a href='{parsed_path.path.rsplit('/', 1)[0] or '/'}', class='back-link'>← 返回列表</a>")
            html_content.append("</div>")
            html_content.append("</body>")
            html_content.append("</html>")
            
            encoded = '\n'.join(html_content).encode('utf-8')
            self.send_response(http.server.HTTPStatus.OK)
            self.send_header("Content-type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            return self.wfile.write(encoded)
            
        except Exception as e:
            self.send_error(http.server.HTTPStatus.INTERNAL_SERVER_ERROR, f"处理请求时出错: {str(e)}")
            return None

    # 重写日志方法，只在控制台显示访问信息
    def log_message(self, format, *args):
        print(f"访问: {self.client_address[0]} - {format%args}")

"""获取本机局域网IP地址"""
def get_local_ip():
    """获取本机局域网IP地址"""
    try:
        # 创建临时socket连接来获取本地IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception as e:
        print(f"获取本地IP地址失败: {e}")
        return "127.0.0.1"

def main():
    try:
        print(f"文件共享服务启动中...")
        print(f"共享目录: {BASE_DIRECTORY}")
        
        # 确保共享目录存在
        os.makedirs(BASE_DIRECTORY, exist_ok=True)
        
        # 允许地址重用，避免端口占用问题
        class ReusableTCPServer(socketserver.TCPServer):
            allow_reuse_address = True  # 关键：允许端口重用
        
        with ReusableTCPServer(("", PORT), FileServerHandler) as httpd:
            local_ip = get_local_ip()
            server_info = {
                "ip": local_ip,
                "port": PORT,
                "url": f"http://{local_ip}:{PORT}"
            }
            with open(INFO_FILE, "w", encoding="utf-8") as f:
                json.dump(server_info, f)
            print(f"\n服务已启动，局域网内可通过以下地址访问:")
            print(f"http://{local_ip}:{PORT}")
            print(f"本地访问地址: http://127.0.0.1:{PORT}")
            print("\n按Ctrl+C停止服务")
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\n服务已停止")
    except Exception as e:
        print(f"服务器启动失败: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
