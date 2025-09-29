import os
import json
import socket
import http.server
import socketserver
import html
from urllib.parse import urlparse, unquote, parse_qs, quote

# 配置参数 - 修改为共享records目录
BASE_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "records")  # 会话存储目录
PORT = 8080  # 服务端口
INFO_FILE = "server_info.json"  # 服务器信息文件

class FileServerHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        # 确保共享目录存在
        os.makedirs(BASE_DIRECTORY, exist_ok=True)
        super().__init__(*args, directory=BASE_DIRECTORY, **kwargs)
    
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
                display: flex; /* Use flexbox for alignment */
                justify-content: space-between; /* Space out items */
                align-items: center;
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
                overflow: hidden; /* Prevent link from taking all space */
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
            .download-btn {
                display: inline-block;
                padding: 4px 8px;
                background-color: #3498db;
                color: white !important;
                border-radius: 4px;
                text-decoration: none;
                font-size: 0.8em;
                margin-left: 5px;
                white-space: nowrap; /* Prevent button text from wrapping */
            }
            .download-btn:hover {
                background-color: #2980b9;
                color: white !important;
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
        display_path = os.path.relpath(path, BASE_DIRECTORY)
        if display_path == '.':
            display_path = '/'
        else:
            display_path = '/' + display_path.replace(os.sep, '/')
        html_content.append(f"<div class='path-display'>当前路径: {html.escape(display_path)}</div>")
        
        # 返回上级目录链接
        if path != BASE_DIRECTORY:
            parent_dir = os.path.dirname(path)
            rel_parent = os.path.relpath(parent_dir, BASE_DIRECTORY)
            href_parent = "" if rel_parent == "." else rel_parent.replace(os.sep, '/')
            html_content.append(f"<div class='back-link'><a href='/{href_parent}'>← 返回上级目录</a></div>")
        
        html_content.append("<ul class='file-list'>")
        
        for name in file_list:
            fullname = os.path.join(path, name)
            displayname = name
            
            # 构建链接路径
            current_relpath = os.path.relpath(path, BASE_DIRECTORY)
            if current_relpath == ".":
                current_relpath = ""
            href = os.path.join(current_relpath, name).replace(os.sep, '/')
            
            # 添加图标和链接
            if os.path.isdir(fullname):
                html_content.append(f"""
                    <li class='file-item'>
                        <a href='/{href}/'>
                            <span class='folder-icon'>📁</span>
                            <span class='file-name'>{html.escape(displayname)}/</span>
                        </a>
                    </li>
                """)
            else:
                is_txt = name.lower().endswith('.txt')
                icon = "<span class='txt-icon'>📄</span>" if is_txt else "<span class='file-icon'>📄</span>"
                link_target = f"/{href}" if is_txt else f"/{href}?download=1" # Non-txt files link directly to download
                
                html_content.append(f"""
                    <li class='file-item'>
                        <a href='{link_target}'>
                            {icon}
                            <span class='file-name'>{html.escape(displayname)}</span>
                        </a>
                        <a href='/{href}?download=1' class='download-btn'>下载</a>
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
        self.wfile.write(encoded)

    def send_head(self):
        """重写发送头方法，处理目录、文件下载和文件预览"""
        path = self.translate_path(self.path)
        parsed_path = urlparse(self.path)
        query_params = parse_qs(parsed_path.query)
        
        # === FIX IS HERE ===
        # 首先处理目录
        if os.path.isdir(path):
            # Directly call your custom list_directory method.
            # It handles writing the response and implicitly returns None,
            # which correctly tells the server the request is finished.
            self.list_directory(path)
            return None
        # ===================

        # 如果路径不是一个存在的文件，则返回404
        if not os.path.isfile(path):
            self.send_error(http.server.HTTPStatus.NOT_FOUND, "File not found")
            return None

        # 检查是否是强制下载请求
        is_download = 'download' in query_params and query_params['download'][0] == '1'
        
        # 处理文件下载请求
        if is_download:
            try:
                f = open(path, 'rb')
                self.send_response(http.server.HTTPStatus.OK)
                self.send_header("Content-type", "application/octet-stream")
                
                filename = os.path.basename(path)
                encoded_filename = quote(filename)
                self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{encoded_filename}")
                
                fs = os.fstat(f.fileno())
                self.send_header("Content-Length", str(fs.st_size))
                self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                self.end_headers()
                return f
            except IOError:
                self.send_error(http.server.HTTPStatus.NOT_FOUND, "File not found")
                return None
        
        # 处理TXT文件预览
        if path.lower().endswith('.txt'):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # 构建HTML页面显示TXT内容
                html_content = f"""
                <!DOCTYPE HTML>
                <html lang='zh-CN'>
                <head>
                    <meta charset='utf-8'>
                    <meta name='viewport' content='width=device-width, initial-scale=1.0'>
                    <title>{html.escape(os.path.basename(path))} - 预览</title>
                    <style>
                        body {{ font-family: 'Segoe UI', sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; background-color: #f8f9fa; }}
                        .header {{ margin-bottom: 20px; padding-bottom: 10px; border-bottom: 1px solid #e1e4e8; }}
                        .back-link {{ color: #2980b9; text-decoration: none; display: inline-block; }}
                        .download-btn {{ display: inline-block; padding: 8px 16px; background-color: #3498db; color: white; border-radius: 4px; text-decoration: none; margin-left: 20px; }}
                        .txt-content {{ background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); white-space: pre-wrap; word-wrap: break-word; font-family: 'Consolas', monospace; line-height: 1.6; }}
                    </style>
                </head>
                <body>
                    <div class='header'>
                        <a href='{html.escape(parsed_path.path.rsplit('/', 1)[0] or '/')}' class='back-link'>← 返回列表</a>
                        <a href='?download=1' class='download-btn'>下载文件</a>
                        <h1>{html.escape(os.path.basename(path))}</h1>
                    </div>
                    <div class='txt-content'>{html.escape(content)}</div>
                </body>
                </html>
                """
                encoded = html_content.encode('utf-8')
                self.send_response(http.server.HTTPStatus.OK)
                self.send_header("Content-type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return None
            except (IOError, UnicodeDecodeError):
                self.send_error(http.server.HTTPStatus.INTERNAL_SERVER_ERROR, "Cannot read or decode file. Try downloading it instead.")
                return None

        # 对于其他类型的文件，直接触发下载
        self.send_response(http.server.HTTPStatus.FOUND)
        self.send_header('Location', f'{self.path}?download=1')
        self.end_headers()
        return None

    # 重写日志方法，只在控制台显示访问信息
    def log_message(self, format, *args):
        print(f"访问: {self.client_address[0]} - {format % args}")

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

def main():
    try:
        print("文件共享服务启动中...")
        print(f"共享目录: {BASE_DIRECTORY}")
        os.makedirs(BASE_DIRECTORY, exist_ok=True)
        
        # 允许地址重用
        class ReusableTCPServer(socketserver.TCPServer):
            allow_reuse_address = True
        
        with ReusableTCPServer(("", PORT), FileServerHandler) as httpd:
            local_ip = get_local_ip()
            server_info = {
                "ip": local_ip,
                "port": PORT,
                "url": f"http://{local_ip}:{PORT}"
            }
            with open(INFO_FILE, "w", encoding="utf-8") as f:
                json.dump(server_info, f)
            print("\n服务已启动，局域网内可通过以下地址访问:")
            print(f"http://{local_ip}:{PORT}")
            print(f"本地访问地址: http://127.0.0.1:{PORT}")
            print("\n按Ctrl+C停止服务")
            httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
    except Exception as e:
        print(f"服务器启动失败: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()