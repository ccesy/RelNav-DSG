#!/usr/bin/env python3
"""Local operator page for associating a scan with one visually confirmed person."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import secrets
import rclpy
from relnav_msgs.srv import FollowEvent

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReLNav 跟随绑定</title>
<style>body{max-width:38rem;margin:5vh auto;padding:1rem;font:18px system-ui}
button,textarea{font:inherit;margin:.5rem 0;padding:.6rem}video,textarea{width:95%}
button{color:white;background:#075669;border:0;border-radius:4px}</style>
<h1>指定人员跟随</h1>
<p>请确认扫码人与机器人前方 3 米内的目标一致。多人在场时请佩戴对应的 AprilTag。
确认后机器人可能开始移动。请先清空通行区域。</p>
<button id="scan">扫描二维码</button><video playsinline muted></video>
<label>核对会话、人员代号和可选的 AprilTag 编号
<textarea rows="4" placeholder='{"session_id":123,"subject":"operator-7","tag_id":42}'></textarea></label>
<button id="bind">确认身份并绑定</button>
<pre></pre>
<script>
const status=document.querySelector('pre'), data=document.querySelector('textarea'),
 video=document.querySelector('video');
document.querySelector('#scan').onclick=async()=>{
 if(!window.BarcodeDetector){status.textContent='浏览器不支持扫码，请粘贴扫码内容。';return}
 let stream;
 try{
  stream=await navigator.mediaDevices.getUserMedia({video:{facingMode:'environment'}});
  video.srcObject=stream;await video.play();
  const scanner=new BarcodeDetector({formats:['qr_code']});
  const end=Date.now()+15000;
  while(Date.now()<end){
   const codes=await scanner.detect(video);
   if(codes.length===1){data.value=codes[0].rawValue;status.textContent='请核对后确认。';return}
   await new Promise(resolve=>setTimeout(resolve,150));
  }
  status.textContent='未读到唯一二维码，请重试。';
 }catch(e){status.textContent=String(e)}
 finally{if(stream)stream.getTracks().forEach(t=>t.stop())}
};
document.querySelector('#bind').onclick=async()=>{
 try{
  const result=await fetch(location.pathname,{method:'POST',
    headers:{'Content-Type':'application/json'},body:data.value});
  status.textContent=await result.text()
 }catch(e){status.textContent=String(e)}
};
</script></html>"""


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8091)
    args,ros=parser.parse_known_args()
    rclpy.init(args=ros)
    node=rclpy.create_node('follow_scan_web')
    client=node.create_client(FollowEvent,'/trackwam_follow_node/bind_follow_scan')
    token='/'+secrets.token_urlsafe(24)
    host='127.0.0.1:'+str(args.port)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):
            pass  # Avoid logging session identifiers and the private page URL.

        def reply(self,status,body,mime='text/plain'):
            self.send_response(status)
            self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Referrer-Policy','no-referrer')
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            if self.path!=token or self.headers.get('Host')!=host:
                return self.reply(404,'Unknown page')
            self.reply(200,PAGE,'text/html')

        def do_POST(self):
            if self.path!=token or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host:
                return self.reply(403,'Rejected page')
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=1024 or self.headers.get_content_type()!='application/json':
                    return self.reply(400,'Invalid scan payload')
                ticket=json.loads(self.rfile.read(n))
                if not isinstance(ticket,dict) or not isinstance(ticket.get('subject'),str):
                    return self.reply(400,'Expected scan JSON with subject alias')
                if not client.wait_for_service(timeout_sec=.5):
                    return self.reply(503,'Follow service unavailable')
                future=client.call_async(FollowEvent.Request(label=json.dumps(ticket)))
                rclpy.spin_until_future_complete(node,future,timeout_sec=3.)
                if not future.done():
                    return self.reply(504,'Pending. Verify current session before retrying.')
                result=future.result()
                self.reply(200 if result.success else 409,result.message)
            except (ValueError,TypeError):
                self.reply(400,'Invalid scan JSON')

    try:
        # Bind exclusively to loopback. A scan is a label, not a credential.
        with HTTPServer(('127.0.0.1',args.port),Handler) as server:
            print('http://'+host+token,flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__=='__main__':
    main()
