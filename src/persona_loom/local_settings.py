"""Local credentials kept outside task artifacts and the web file route."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

KEYS = {"openai_api_key": "OPENAI_API_KEY", "hf_token": "HF_TOKEN"}
OPENAI_CREDENTIAL_REQUIRED = (
    "缺少 OpenAI API Key。请填写任务目录下 settings/api.local.json 的 openai_api_key，"
    "或设置环境变量 OPENAI_API_KEY。"
)


def settings_path(home):
    return Path(home).resolve() / "settings" / "api.local.json"


class LocalSettings:
    def __init__(self, home):
        self.path = settings_path(home)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(dict.fromkeys(KEYS, ""), handle, indent=2)
                handle.write("\n")

    def read(self):
        try:
            value = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return dict.fromkeys(KEYS, "")
        except (UnicodeError, json.JSONDecodeError):
            raise ValueError("本地 API 配置不是有效 JSON，请检查 api.local.json。") from None
        if not isinstance(value, dict) or set(value) - KEYS.keys() or any(
                not isinstance(v, str) for v in value.values()):
            raise ValueError("api.local.json 仅支持字符串字段 openai_api_key 和 hf_token。")
        return {key: value.get(key, "").strip() for key in KEYS}

    def default_model(self):
        path = self.path.with_name("training.local.json")
        try:
            value = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return ""
        except (UnicodeError, json.JSONDecodeError):
            raise ValueError("本地训练配置不是有效 JSON，请检查 training.local.json。") from None
        if (not isinstance(value, dict) or set(value) - {"model"}
                or not isinstance(value.get("model", ""), str)):
            raise ValueError("training.local.json 仅支持字符串字段 model。")
        return value.get("model", "").strip()

    def save(self, **updates):
        current = self.read()
        replacement = {key: (updates.get(key) or "").strip() for key in KEYS}
        current.update({key: value for key, value in replacement.items() if value})
        path = None
        try:
            # The temp file and any editor backups live in the blocked settings directory.
            with tempfile.NamedTemporaryFile("w", dir=self.path.parent, prefix=".api-", suffix=".local.json",
                    encoding="utf-8", delete=False) as handle:
                path = Path(handle.name)
                json.dump(current, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            path.replace(self.path)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    @staticmethod
    def from_environment(key):
        value = os.environ.get(KEYS[key], "").strip()
        if key == "hf_token" and not value:
            return os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
        return value

    def effective(self):
        return {key: value or self.from_environment(key) for key, value in self.read().items()}

    def status(self):
        local = self.read()
        result = []
        for field, label in (("openai_api_key", "OpenAI"), ("hf_token", "Hugging Face")):
            source = "本地文件" if local[field] else "环境变量" if self.from_environment(field) else "未配置"
            result.append(f"{label}：{source}")
        return "；".join(result)
