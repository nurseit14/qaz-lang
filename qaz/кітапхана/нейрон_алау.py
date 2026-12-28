"""нейрон_алау: нейрон_өз модулінің PyTorch баламасы (GPU-да жылдам оқыту үшін).

Атаулар мен әдістер нейрон_өз.qaz-бен бірдей, сондықтан Qaz тіліндегі модель
коды өзгеріссіз екі қозғалтқышта да орындалады.
"""
import contextlib
import os as _os

import numpy as _np
import torch as _torch
import torch.nn as _nn
import torch.nn.functional as _F

қозғалтқыш = "алау"

# ---- бірнеше GPU (torchrun арқылы іске қосылса) ----
# torchrun әр GPU-ға бір процесс ашады және WORLD_SIZE, RANK, LOCAL_RANK айнымалыларын береді.
процестер_саны = int(_os.environ.get("WORLD_SIZE", "1"))
процесс_нөмірі = int(_os.environ.get("RANK", "0"))
_жергілікті = int(_os.environ.get("LOCAL_RANK", "0"))
_GPU = _torch.cuda.is_available()
if процестер_саны > 1:
    import torch.distributed as _dist
    if _GPU:
        _torch.cuda.set_device(_жергілікті)
    _dist.init_process_group("nccl" if _GPU else "gloo")
құрылғы = (f"cuda:{_жергілікті}" if процестер_саны > 1 else "cuda") if _GPU else "cpu"
басты_ма = процесс_нөмірі == 0     # журнал жазу мен сақтауды тек басты процесс істейді


# ---- torch.Tensor-ға қазақша әдістер ----
def _қос_әдіс(аты, функция, сипат_па=False):
    setattr(_torch.Tensor, аты, property(функция) if сипат_па else функция)


def _пішінін_өзгерт(өзі, *пішін):
    if len(пішін) == 1 and isinstance(пішін[0], (list, tuple)):
        пішін = пішін[0]
    return өзі.reshape(*пішін)


def _градиент_ал(өзі):
    return None if өзі.grad is None else өзі.grad.detach().cpu().numpy()


def _градиент_қой(өзі, мән):
    өзі.grad = None if мән is None else _torch.as_tensor(мән, device=өзі.device)


_torch.Tensor.пішін = _torch.Tensor.shape   # дескриптор: torch.compile-мен үйлесімді
_қос_әдіс("деректер", lambda өзі: өзі.detach().cpu().numpy(), сипат_па=True)
_torch.Tensor.градиент = property(_градиент_ал, _градиент_қой)
_қос_әдіс("пішінін_өзгерт", _пішінін_өзгерт)
_қос_әдіс("ауыстыр", lambda өзі, о1=-2, о2=-1: өзі.transpose(о1, о2))
_қос_әдіс("қосынды", lambda өзі, ось=None, сақта=False:
          өзі.sum() if ось is None else өзі.sum(dim=ось, keepdim=сақта))
_қос_әдіс("орташа", lambda өзі, ось=None, сақта=False:
          өзі.mean() if ось is None else өзі.mean(dim=ось, keepdim=сақта))
_қос_әдіс("ең_үлкен", lambda өзі, ось=None, сақта=False:
          өзі.max().detach() if ось is None else өзі.amax(dim=ось, keepdim=сақта).detach())
_қос_әдіс("экспонента", lambda өзі: өзі.exp())
_қос_әдіс("логарифм", lambda өзі: өзі.log())
_қос_әдіс("танх", lambda өзі: өзі.tanh())
_қос_әдіс("релу", lambda өзі: _F.relu(өзі))
_қос_әдіс("гелу", lambda өзі: _F.gelu(өзі, approximate="tanh"))
_қос_әдіс("мән", lambda өзі: өзі.item())
_қос_әдіс("ажырат", lambda өзі: өзі.detach())
def _кері_тарату(өзі, градиент=None):
    if _КҮЙ["масштабтаушы"] is not None and градиент is None:
        _КҮЙ["масштабтаушы"].scale(өзі).backward()
    else:
        өзі.backward(градиент)


_КҮЙ = {"масштабтаушы": None, "опт": None, "түрі": None}
_қос_әдіс("кері_тарату", _кері_тарату)
_қос_әдіс("бөл", lambda өзі, бөлік, ось=-1: list(өзі.chunk(бөлік, dim=ось)))


def тензор(деректер):
    return _torch.as_tensor(_np.asarray(деректер), device=құрылғы)


Тензор = _torch.Tensor


def софтмакс(х, ось=-1):
    return _F.softmax(х, dim=ось)


def айқас_энтропия(логиттер, мақсат):
    return _F.cross_entropy(логиттер.float(), мақсат)


def біріктір(тензорлар, ось=-1):
    return _torch.cat(list(тензорлар), dim=ось)


def гелу(х):
    return _F.gelu(х, approximate="tanh")


градиентсіз = _torch.no_grad


def себепті_назар(қ, к, м):
    """FlashAttention сияқты жылдам ядро: нәтижесі қолмен жазылған назармен бірдей."""
    return _F.scaled_dot_product_attention(қ, к, м, is_causal=True)


def құрастыр(модель):
    """torch.compile: GPU-да оқытуды шамамен 1.3–2 есе жылдамдатады."""
    try:
        return _torch.compile(модель)
    except Exception as қате:  # noqa: BLE001
        print("құрастыру сәтсіз, қарапайым режим:", қате)
        return модель


def себепті_маска(ұзындық_т):
    маска = _torch.full((ұзындық_т, ұзындық_т), -1e9, device=құрылғы).triu(1)
    return маска


# ---- модульдер ----
class Модуль(_nn.Module):
    def __init__(self, *а, **к):
        super().__init__()

    def forward(self, *а, **к):
        return self.алға(*а, **к)

    def атаулы_параметрлер(self, алды=""):
        return [(алды + аты, п) for аты, п in self.named_parameters()]

    def параметрлер(self):
        return list(self.parameters())

    def параметр_саны(self):
        return sum(п.numel() for п in self.parameters())

    def құрылғыға(self):
        return self.to(құрылғы)

    def оқыту(self):
        return self.train()

    def бағалау(self):
        return self.eval()

    def күйді_сақта(self, жол):
        _np.savez(жол, **{аты: п.detach().float().cpu().numpy()
                          for аты, п in self.named_parameters()})

    def күйді_жүкте(self, жол):
        with _np.load(жол) as деректер:
            for аты, п in self.named_parameters():
                with _torch.no_grad():
                    п.copy_(_torch.as_tensor(деректер[аты]))


class МодульТізімі(_nn.ModuleList, Модуль):
    def __init__(self, модульдер):
        _nn.ModuleList.__init__(self, модульдер)


class Сызықтық(Модуль):
    """у = х · С + ы (салмақ пішіні [кіріс, шығыс], нейрон_өз-пен бірдей)."""

    def __init__(self, кіріс, шығыс, ауытқу=True):
        super().__init__()
        self.салмақ = _nn.Parameter(_torch.randn(кіріс, шығыс) * 0.02)
        self.ығысу = _nn.Parameter(_torch.zeros(шығыс)) if ауытқу else None

    def алға(self, х):
        у = х @ self.салмақ
        return у + self.ығысу if self.ығысу is not None else у


class Ендіру(Модуль):
    def __init__(self, саны, өлшем):
        super().__init__()
        self.салмақ = _nn.Parameter(_torch.randn(саны, өлшем) * 0.02)

    def алға(self, индекстер):
        return _F.embedding(индекстер, self.салмақ)


class ҚабатНорма(Модуль):
    def __init__(self, өлшем, эпсилон=1e-5):
        super().__init__()
        self.салмақ = _nn.Parameter(_torch.ones(өлшем))
        self.ығысу = _nn.Parameter(_torch.zeros(өлшем))
        self.эпсилон = эпсилон

    def алға(self, х):
        return _F.layer_norm(х, (х.shape[-1],), self.салмақ, self.ығысу, self.эпсилон)


class Өшіру(Модуль):
    def __init__(self, ықтималдық=0.0):
        super().__init__()
        self.ықтималдық = ықтималдық

    def алға(self, х):
        return _F.dropout(х, self.ықтималдық, self.training)


class Адам:
    def __init__(self, параметрлер, оқу_қарқыны=1e-3, бета1=0.9, бета2=0.95,
                 эпсилон=1e-8, салмақ_әлсіреуі=0.0):
        параметрлер = list(параметрлер)
        топтар = [
            {"params": [п for п in параметрлер if п.dim() >= 2], "weight_decay": салмақ_әлсіреуі},
            {"params": [п for п in параметрлер if п.dim() < 2], "weight_decay": 0.0},
        ]
        self._опт = _torch.optim.AdamW(топтар, lr=оқу_қарқыны, betas=(бета1, бета2), eps=эпсилон,
                                       fused=_GPU)
        _КҮЙ["опт"] = self._опт
        self._шектелді = False

    def күйді_сақта(self, жол):
        _torch.save(self._опт.state_dict(), жол)

    def күйді_жүкте(self, жол):
        self._опт.load_state_dict(_torch.load(жол, map_location=құрылғы))

    def қарқынды_қой(self, мән):
        for топ in self._опт.param_groups:
            топ["lr"] = мән

    def градиенттерді_нөлде(self):
        self._опт.zero_grad(set_to_none=True)

    def қадам(self):
        м = _КҮЙ["масштабтаушы"]
        if м is None:
            self._опт.step()
        else:
            м.step(self._опт)
            м.update()


def градиентті_шекте(параметрлер, ең_көп_норма):
    м = _КҮЙ["масштабтаушы"]
    if м is not None and _КҮЙ["опт"] is not None:
        м.unscale_(_КҮЙ["опт"])
    return float(_nn.utils.clip_grad_norm_(list(параметрлер), ең_көп_норма))


@contextlib.contextmanager
def аралас_дәлдік():
    """GPU-да bfloat16/float16 аралас дәлдік (жылдамырақ, жад аз)."""
    if not _GPU:
        yield
        return
    if _КҮЙ["түрі"] is None:
        # bfloat16 тек Ampere (8.0) және жаңа GPU-да; T4/P100-де float16 + градиент масштабтау
        жаңа = _torch.cuda.get_device_capability()[0] >= 8
        _КҮЙ["түрі"] = _torch.bfloat16 if жаңа else _torch.float16
        if not жаңа:
            _КҮЙ["масштабтаушы"] = _torch.amp.GradScaler("cuda")
    with _torch.autocast("cuda", dtype=_КҮЙ["түрі"]):
        yield


def бума_ал(токендер, бума, ұзындық_т):
    басы = _np.random.randint(0, len(токендер) - ұзындық_т - 1, бума)
    х = _np.stack([_np.asarray(токендер[б:б + ұзындық_т], dtype=_np.int64) for б in басы])
    у = _np.stack([_np.asarray(токендер[б + 1:б + 1 + ұзындық_т], dtype=_np.int64) for б in басы])
    х, у = _torch.from_numpy(х), _torch.from_numpy(у)
    if _GPU:
        return х.pin_memory().to(құрылғы, non_blocking=True), у.pin_memory().to(құрылғы, non_blocking=True)
    return х, у


def ықтималдықтар(логиттер):
    return _F.softmax(логиттер.float(), dim=-1).detach().cpu().numpy()


def тұқым(сан):
    # Модель салмақтары барлық процесте бірдей болуы үшін torch тұқымы ортақ; ал бумалар әр процесте
    # әртүрлі болуы керек, сондықтан numpy тұқымына процесс нөмірі қосылады.
    _torch.manual_seed(сан)
    _np.random.seed(сан + процесс_нөмірі)


# ---- бірнеше GPU-мен оқыту (DDP) ----
def үлестір(модель):
    """Модельді DistributedDataParallel-ға орау: кері таратудан кейін градиенттер барлық GPU
    арасында орташаланады. Бір GPU болса, модельді өзгеріссіз қайтарады."""
    if процестер_саны == 1:
        return модель
    from torch.nn.parallel import DistributedDataParallel
    return DistributedDataParallel(модель, device_ids=[_жергілікті] if _GPU else None,
                                   broadcast_buffers=False)


def синхрондаусыз(модель, керек):
    """Градиент жинақтаудың аралық қадамдарында GPU-лар арасындағы алмасуды өткізіп жіберу."""
    if керек and процестер_саны > 1 and hasattr(модель, "no_sync"):
        return модель.no_sync()
    return contextlib.nullcontext()


def орташа_мән(сан):
    """Барлық процестегі санның орташасы (журнал үшін)."""
    if процестер_саны == 1:
        return сан
    т = _torch.tensor([float(сан)], device=құрылғы)
    _dist.all_reduce(т)
    return т.item() / процестер_саны


def бәрінде_ме(шарт):
    """Кез келген процесте шарт шын болса, бәрінде шын (мысалы, уақыт шегі: бәрі бірге тоқтайды)."""
    if процестер_саны == 1:
        return bool(шарт)
    т = _torch.tensor([1.0 if шарт else 0.0], device=құрылғы)
    _dist.all_reduce(т, op=_dist.ReduceOp.MAX)
    return т.item() > 0


def аяқта():
    if процестер_саны > 1:
        _dist.barrier()
        _dist.destroy_process_group()
