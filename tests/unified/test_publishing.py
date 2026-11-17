import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from lf_tools.artifacts import seal
from persona_loom.contracts import PublishSpec
from persona_loom.publishing import upload


class Hub:
    def __init__(self, root):
        self.root = root
        self.branches = {"main":"base"}
        (root/"base").mkdir(parents=True)
        (root/"base"/"old.bin").write_text("unrelated existing main version")
        (root/"base"/"manifest.json").write_text('{"old":true}')
        self.uploads = []

    def create_repo(self,*args,**kwargs):
        pass

    def model_info(self,repo_id,revision="main"):
        return SimpleNamespace(private=True,sha=self.branches.get(revision,revision))

    def list_repo_refs(self,*args):
        return SimpleNamespace(branches=[SimpleNamespace(name=n) for n in self.branches])

    def create_branch(self,repo_id,branch,revision):
        self.branches[branch] = revision

    def list_repo_files(self,repo_id,revision):
        return [p.name for p in (self.root/self.branches.get(revision,revision)).iterdir()]

    def download(self,repo_id,filename,revision,**kwargs):
        return str(self.root/self.branches.get(revision,revision)/filename)

    def upload_folder(self,**kwargs):
        assert kwargs["parent_commit"] == self.branches[kwargs["revision"]]
        self.uploads.append(kwargs)
        commit = "published"
        shutil.copytree(kwargs["folder_path"],self.root/commit)
        self.branches[kwargs["revision"]] = commit
        return SimpleNamespace(oid=commit)


def test_publish_new_branch_from_existing_repo_and_resume(tmp_path,monkeypatch):
    root = tmp_path/"run"
    folder = root/"release"
    folder.mkdir(parents=True)
    (folder/"adapter_model.safetensors").write_bytes(b"test-adapter")
    seal(folder,{"kind":"persona_lora_release"})
    api = Hub(tmp_path/"remote")
    monkeypatch.setattr("huggingface_hub.hf_hub_download",api.download)
    spec = PublishSpec(repo_id="user/model",version="v2")
    result = upload(root,spec,api=api)
    assert result["verified"]
    assert api.branches["main"] == "base"
    assert api.uploads[0]["delete_patterns"] == ["old.bin"]
    assert upload(root,spec,api=api) == result
    assert len(api.uploads) == 1


def test_preexisting_version_is_never_overwritten(tmp_path):
    root = tmp_path/"run"
    (root/"release").mkdir(parents=True)
    seal(root/"release",{})
    api = Hub(tmp_path/"remote")
    api.branches["release-v1"] = "base"
    with pytest.raises(ValueError,match="不会覆盖"):
        upload(root,PublishSpec(repo_id="user/model",version="v1"),api=api)
    assert not api.uploads
