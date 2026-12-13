"""ACT-L 的公共部分（训练与评测共用）：语言条件、归一化、模型构造、checkpoint 读写。
【自主改动，非官方 ACT】复现部分是 LeRobot 0.7.1 的 ACTPolicy（Apache-2.0，未改源码）；语言条件化的做法是：
冻结的 CLIP ViT-B/32 文本编码器（openai/clip-vit-base-patch32）句向量，经 ACT 现成的
observation.environment_state 入口投影成 1 个语言 token 进入 ACT 编码器。
"""
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

TEXT_REPO = "openai/clip-vit-base-patch32"
CAMS = ["observation.images.image", "observation.images.image2"]
IMG_MEAN = (0.485, 0.456, 0.406)
IMG_STD = (0.229, 0.224, 0.225)


@torch.no_grad()
def encode_text(texts, device="cuda"):
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained(TEXT_REPO, local_files_only=True)
    enc = CLIPTextModelWithProjection.from_pretrained(TEXT_REPO, local_files_only=True).eval().to(device)
    e = enc(**tok(list(texts), padding=True, truncation=True, return_tensors="pt").to(device)).text_embeds
    return torch.nn.functional.normalize(e.float(), dim=-1).cpu()


def make_policy(device="cuda"):
    vis = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256))
    cfg = ACTConfig(
        input_features={**{c: vis for c in CAMS},
                        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
                        "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(512,))},
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        chunk_size=50, n_action_steps=10, device=device)
    return ACTPolicy(cfg).to(device)


class Norm:
    """stats：state/action 的 mean、std（只用训练局）与语言向量的中心、尺度。"""

    def __init__(self, stats, device="cuda"):
        self.s = {k: v.to(device) for k, v in stats.items()}
        self.img_mean = torch.tensor(IMG_MEAN, device=device).view(1, 3, 1, 1)
        self.img_std = torch.tensor(IMG_STD, device=device).view(1, 3, 1, 1)

    def image(self, x):   # float [0,1]，BCHW
        return (x - self.img_mean) / self.img_std

    def state(self, x):
        return (x - self.s["state_mean"]) / self.s["state_std"]

    def lang(self, e):
        return (e - self.s["lang_mean"]) / self.s["lang_std"]

    def action(self, a):
        return (a - self.s["action_mean"]) / self.s["action_std"]

    def unaction(self, a):
        return a * self.s["action_std"] + self.s["action_mean"]


def load_for_eval(ckpt, device="cuda"):
    """返回 (policy, preprocessor, postprocessor)，可直接交给 LeRobot rollout()。
    输入为 env_preprocessor 之后的观测（图像 [0,1] BCHW、8 维状态、task 文本列表）。仿真须用 obs_size=256。
    """
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    policy = make_policy(device)
    policy.load_state_dict(c["model"])
    policy.eval()
    norm = Norm(c["stats"], device)
    cache = {}

    def pre(obs):
        texts = list(obs["task"])
        new = sorted({t for t in texts if t not in cache})
        if new:
            cache.update(zip(new, encode_text(new, device)))
        for k in CAMS:
            assert tuple(obs[k].shape[1:]) == (3, 256, 256), f"{k} 形状 {tuple(obs[k].shape)}，须 --obs-size 256"
        out = {k: norm.image(obs[k].to(device)) for k in CAMS}
        out["observation.state"] = norm.state(obs["observation.state"].to(device).float())
        out["observation.environment_state"] = norm.lang(torch.stack([cache[t] for t in texts]).to(device))
        return out

    def post(a):
        return norm.unaction(a.to(device)).cpu()

    return policy, pre, post
