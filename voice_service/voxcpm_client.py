#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VoxCPM1.5 常驻服务 —— 外部调用客户端（跨机可用，仅依赖 Python 标准库）

服务本体是 C++ 的 voxcpm-server.exe，进程启动时把模型一次性加载进显存并常驻，
之后所有 HTTP 请求复用同一个模型实例（不再重复加载）。本脚本是"外部服务"侧：
负责健康检查、注册音色、合成语音、列出/删除音色。

用法见 README.md。设计要点：
  - 只用标准库（urllib / json / mimetypes），不装任何 pip 包即可运行。
  - 默认 response_format=wav（内建编码器，不依赖 ffmpeg）；要 mp3/opus 需服务端编译
    时启用且系统 PATH 有 ffmpeg。
  - 所有路径相对脚本自身，不硬编码任何本机绝对路径。
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, Optional


class VoxCPMError(RuntimeError):
    """服务端返回错误或网络错误。"""


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    timeout: float = 120.0,
) -> Any:
    """发 JSON 请求，返回解析后的 JSON；出错抛 VoxCPMError。"""
    data = None
    headers: Dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")
        try:
            detail = json.loads(body).get("error", {}).get("message", body)
        except Exception:
            detail = body
        raise VoxCPMError(f"HTTP {e.code} {method} {url}: {detail}") from e
    except urllib.error.URLError as e:
        raise VoxCPMError(f"无法连接 {url}: {e.reason}（服务是否已启动？host/port 是否正确？）") from e


def _http_bytes(
    url: str,
    *,
    payload: Dict[str, Any],
    api_key: Optional[str],
    timeout: float,
    out_path: str,
) -> int:
    """发 JSON 请求，把二进制音频响应写入文件，返回字节数。"""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get("Content-Type", "")
            body = resp.read()
            # 出错时服务端返回 JSON error，而不是音频
            if "application/json" in content_type:
                try:
                    detail = json.loads(body.decode("utf-8")).get("error", {})
                    raise VoxCPMError(f"合成失败: {detail}")
                except VoxCPMError:
                    raise
                except Exception:
                    pass
            os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(body)
            return len(body)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "ignore")
        raise VoxCPMError(f"HTTP {e.code} 合成请求失败: {err_body}") from e
    except urllib.error.URLError as e:
        raise VoxCPMError(f"无法连接 {url}: {e.reason}") from e


def _http_multipart(
    url: str,
    *,
    fields: Dict[str, str],
    file_field: str,
    file_path: str,
    api_key: Optional[str],
    timeout: float,
) -> Any:
    """纯标准库实现 multipart/form-data 上传（用于注册音色）。"""
    boundary = "----VoxCPMBoundary" + uuid.uuid4().hex
    parts = []

    def add_field(name: str, value: str) -> None:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )

    for name, value in fields.items():
        add_field(name, value)

    filename = os.path.basename(file_path)
    ctype = mimetypes.guess_type(filename)[0] or "audio/wav"
    with open(file_path, "rb") as f:
        file_bytes = f.read()
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "ignore")
        raise VoxCPMError(f"HTTP {e.code} 注册音色失败: {err_body}") from e
    except urllib.error.URLError as e:
        raise VoxCPMError(f"无法连接 {url}: {e.reason}") from e


class VoxCPMClient:
    """voxcpm-server 的轻量客户端。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        model_name: str = "voxcpm-1.5",
        api_key: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout

    def health(self) -> Dict[str, Any]:
        """健康检查（无需鉴权）。服务已起且模型加载完成后返回 {'status':'ok'}。"""
        return _http_json(self.base_url + "/healthz", timeout=10.0)

    def wait_ready(self, max_wait: float = 300.0, interval: float = 1.0) -> None:
        """
        等服务就绪。注意：/healthz 在 listen() 之后才可访问，而 listen() 在模型
        加载完成之后，所以 healthz 返回 ok 即代表模型已常驻加载完毕。
        """
        deadline = time.time() + max_wait
        last_err: Optional[Exception] = None
        while time.time() < deadline:
            try:
                self.health()
                return
            except VoxCPMError as e:
                last_err = e
                time.sleep(interval)
        raise VoxCPMError(f"等待服务就绪超时（{max_wait}s）: {last_err}")

    def register_voice(
        self,
        voice_id: str,
        prompt_text: str,
        prompt_audio: str,
    ) -> Dict[str, Any]:
        """
        注册音色：上传一段参考音频 + 它的逐字文本。返回音色元数据。
        voice_id 只允许字母/数字/ - _ .；同名已存在会返回 409。
        """
        if not os.path.isfile(prompt_audio):
            raise VoxCPMError(f"参考音频不存在: {prompt_audio}")
        return _http_multipart(
            self.base_url + "/v1/voices",
            fields={"id": voice_id, "text": prompt_text},
            file_field="audio",
            file_path=prompt_audio,
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def get_voice(self, voice_id: str) -> Dict[str, Any]:
        return _http_json(
            self.base_url + "/v1/voices/" + urllib.parse.quote(voice_id),
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def delete_voice(self, voice_id: str) -> Any:
        return _http_json(
            self.base_url + "/v1/voices/" + urllib.parse.quote(voice_id),
            method="DELETE",
            api_key=self.api_key,
            timeout=self.timeout,
        )

    def synthesize(
        self,
        text: str,
        voice_id: str,
        out_path: str,
        *,
        response_format: str = "wav",
        speed: float = 1.0,
        stream_format: str = "audio",
        max_attempts: int = 1,
    ) -> int:
        """
        合成语音并保存到 out_path，返回写入字节数。

        stream_format='audio' : 一次性返回完整音频（默认，最简单）。
        stream_format='sse'   : 流式，返回 base64 分块事件；此处会落盘拼接后的 wav。
        response_format: wav/flac/pcm 内建可用；mp3/opus 需服务端启用且系统有 ffmpeg。
        """
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "input": text,
            "voice": voice_id,
            "response_format": response_format,
            "speed": speed,
            "stream_format": stream_format,
            "max-attempts": max_attempts,
        }
        if stream_format == "audio":
            return _http_bytes(
                self.base_url + "/v1/audio/speech",
                payload=payload,
                api_key=self.api_key,
                timeout=self.timeout,
                out_path=out_path,
            )
        # SSE 流式：逐行解析 audio.delta，base64 解码后拼接
        return self._synthesize_sse(payload, out_path)

    def _synthesize_sse(self, payload: Dict[str, Any], out_path: str) -> int:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(
            self.base_url + "/v1/audio/speech",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        chunks = bytearray()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str:
                        continue
                    event = json.loads(data_str)
                    if event.get("type") == "audio.delta":
                        chunks.extend(base64.b64decode(event["delta"]))
                    elif event.get("type") == "audio.completed":
                        break
        except urllib.error.HTTPError as e:
            raise VoxCPMError(f"HTTP {e.code} SSE 合成失败: {e.read().decode('utf-8','ignore')}") from e
        except urllib.error.URLError as e:
            raise VoxCPMError(f"无法连接 {self.base_url}: {e.reason}") from e
        os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(chunks)
        return len(chunks)


def build_parser() -> argparse.ArgumentParser:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(
        description="VoxCPM1.5 常驻服务外部调用客户端",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--url", default="http://127.0.0.1:8080", help="服务地址")
    p.add_argument("--model", default="voxcpm-1.5", help="请求体里的 model 名（须与服务端 --model-name 一致）")
    p.add_argument("--api-key", default=os.environ.get("VOXCPM_API_KEY"), help="Bearer 令牌，也可用环境变量 VOXCPM_API_KEY")
    p.add_argument("--timeout", type=float, default=120.0, help="请求超时秒数")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="健康检查")
    sub.add_parser("wait", help="等服务就绪（模型加载完成）")

    pr = sub.add_parser("register", help="注册音色（上传参考音频+逐字文本）")
    pr.add_argument("--voice", required=True, help="音色 id（字母数字 - _ .）")
    pr.add_argument("--text", required=True, help="参考音频的逐字文本")
    pr.add_argument("--audio", required=True, help="参考音频文件路径（wav）")

    pg = sub.add_parser("get-voice", help="查询音色元数据")
    pg.add_argument("--voice", required=True)

    pd = sub.add_parser("delete-voice", help="删除音色")
    pd.add_argument("--voice", required=True)

    ps = sub.add_parser("synthesize", help="合成语音")
    ps.add_argument("--text", required=True, help="要合成的文本")
    ps.add_argument("--voice", required=True, help="已注册的音色 id")
    ps.add_argument("--out", default=os.path.join(here, "out.wav"), help="输出音频路径")
    ps.add_argument("--format", default="wav", choices=["wav", "flac", "pcm", "mp3", "opus"], help="响应音频格式")
    ps.add_argument("--speed", type=float, default=1.0, help="语速 0.25~4.0（事后重采样，不改模型计算量）")
    ps.add_argument("--stream", default="audio", choices=["audio", "sse"], help="stream_format")
    ps.add_argument("--max-attempts", type=int, default=1, help="重试次数；sse 模式只能为 1")

    return p


def main() -> int:
    args = build_parser().parse_args()
    client = VoxCPMClient(
        base_url=args.url,
        model_name=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
    )
    try:
        if args.cmd == "health":
            print(json.dumps(client.health(), ensure_ascii=False, indent=2))
        elif args.cmd == "wait":
            client.wait_ready()
            print("服务已就绪，模型已常驻加载完成")
        elif args.cmd == "register":
            meta = client.register_voice(args.voice, args.text, args.audio)
            print(json.dumps(meta, ensure_ascii=False, indent=2))
        elif args.cmd == "get-voice":
            print(json.dumps(client.get_voice(args.voice), ensure_ascii=False, indent=2))
        elif args.cmd == "delete-voice":
            print(json.dumps(client.delete_voice(args.voice), ensure_ascii=False, indent=2))
        elif args.cmd == "synthesize":
            n = client.synthesize(
                args.text,
                args.voice,
                args.out,
                response_format=args.format,
                speed=args.speed,
                stream_format=args.stream,
                max_attempts=args.max_attempts,
            )
            print(f"已写入 {args.out}（{n} 字节）")
        return 0
    except VoxCPMError as e:
        print(f"错误: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
