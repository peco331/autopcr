#type: ignore
from io import BytesIO
from typing import List
from .assetmgr import instance as assetmgr
from ..constants import CACHE_DIR
from ..util import aiorequests
from pathlib import Path
from PIL import Image

class imagemgr:
    def __init__(self):
        self.path = Path(CACHE_DIR) / "image"
        self.path.mkdir(parents=True, exist_ok=True)
        self.ver = None

    async def update_image(self, mgr: assetmgr):
        self.ver = mgr.ver

    def get_image_path(self, prefix: str, image_name: str) -> Path:
        return self.path / f"{prefix}_{image_name}"

    async def get_image(self, prefix: str, image_name: str) -> Image:
        path = self.get_image_path(prefix, image_name)
        if path.exists():
            return Image.open(path)
        try:
            image = await assetmgr.get_image(prefix, image_name)
        except Exception:
            return None
        image.save(path)
        return image

    def unit_icon_url(self, unit_id: int, star: int = 3) -> str:
        if unit_id > 100000:
            unit_id //= 100
        star = next((s for s in [6, 3, 1] if s <= star), 3)
        unit = unit_id * 100 + star * 10 + 1
        url = f"/daily/image/unit_icon_unit_{unit}.png"
        return url

    @staticmethod
    async def _fallback_unit_icon(unit_id: int, star: int):
        """Fetch unit icon from local HoshinoBot/kanna_note assets or estertion CDN."""
        cands = list(
            dict.fromkeys(
                [
                    unit_id * 100 + star * 10 + 1,
                    unit_id * 100 + 31,
                    unit_id * 100 + 11,
                    unit_id * 100 + 61,
                ]
            )
        )
        local_dirs = (
            Path("/HoshinoBot/res/img/priconne/unit"),
            Path("/HoshinoBot/hoshino/modules/kanna_note/resource/img/icon"),
        )
        for cand in cands:
            for base_dir, pattern in (
                (local_dirs[0], f"icon_unit_{cand}.png"),
                (local_dirs[1], f"{cand}.png"),
            ):
                p = base_dir / pattern
                if p.is_file():
                    try:
                        with Image.open(p) as im:
                            return im.convert("RGBA")
                    except Exception:
                        pass
        for cand in cands:
            url = f"https://redive.estertion.win/icon/unit/{cand}.webp"
            try:
                resp = await aiorequests.get(url, timeout=10)
                if resp.status_code == 200:
                    raw = await resp.content
                    if raw:
                        with Image.open(BytesIO(raw)) as im:
                            return im.convert("RGBA")
            except Exception:
                continue
        return None

    async def unit_icon(self, unit_id: int, star: int = 3) -> Image:
        if unit_id > 100000:
            unit_id //= 100
        star = next((s for s in [6, 3, 1] if s <= star), 3)
        unit = unit_id * 100 + star * 10 + 1
        path = self.get_image_path("unit_icon", f"unit_{unit}.png")
        if path.exists():
            return Image.open(path)
        try:
            image = await assetmgr.unit_icon(unit)
        except Exception:
            image = await self._fallback_unit_icon(unit_id, star)
        if image is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return image

    async def ex_equip_icon(self, equip_id: int) -> Image:
        path = self.get_image_path("icon_icon", f"extra_equip_{equip_id}.png")
        if path.exists():
            return Image.open(path)
        try:
            image = await assetmgr.ex_equip_icon(equip_id)
        except Exception:
            return None
        image.save(path)
        return image

# should lock before use
instance = imagemgr()
