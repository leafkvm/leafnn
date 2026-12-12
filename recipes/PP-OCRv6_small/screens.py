# SPDX-FileCopyrightText: 2026 LeafKVM Developers <i@kvm.rs>
# SPDX-License-Identifier: AGPL-3.0-only
"""Renders 21 synthetic 1920x1080 screens (settings pages, documents, terminals,
BIOS setup, spreadsheets, ...) in headless Chromium, with the ground truth
from the DOM: one entry per text line, as every text element is
`white-space: nowrap` and so renders as exactly one line.

usage: python -I screens.py --fonts FONTS --seed N OUT

build.py calibrates on the screens of seeds 7, 8, 9, 10 and 11. Chromium
comes from Playwright: `python -m playwright install chromium` (or point
PLAYWRIGHT_BROWSERS_PATH at an existing install).

FONTS must hold these files, all from Google Fonts (SIL Open Font License,
Roboto under Apache-2.0): NotoSansSC.ttf, NotoSerifSC.ttf, NotoSansTC.ttf,
NotoSans.ttf, LXGWWenKaiTC.ttf, ZCOOLXiaoWei.ttf, Roboto.ttf,
JetBrainsMono.ttf, SourceCodePro.ttf.
"""

import argparse
import json
import random
from pathlib import Path

from playwright.sync_api import sync_playwright

PARSER = argparse.ArgumentParser(description="Render synthetic screens with DOM ground truth.")
PARSER.add_argument("--fonts", type=Path, required=True, help="directory holding the font files listed above")
PARSER.add_argument("--seed", type=int, required=True)
PARSER.add_argument("out", type=Path)
ARGS = PARSER.parse_args()
FONTS = ARGS.fonts.resolve()
OUT = ARGS.out.resolve()
OUT.mkdir(parents=True, exist_ok=True)
R = random.Random(ARGS.seed)

ZH_UI = """常规 显示 声音 通知 电源和电池 存储 多任务处理 激活 疑难解答 恢复 投影到此电脑 剪贴板 远程桌面 关于
网络和 Internet 蓝牙和其他设备 个性化 应用 帐户 时间和语言 游戏 辅助功能 隐私和安全性 Windows 更新
确定 取消 应用 保存 删除 重命名 新建文件夹 打开 关闭 最小化 最大化 刷新 返回 下一步 上一步 完成 安装 卸载
设备管理器 磁盘管理 任务管理器 控制面板 命令提示符 资源管理器 系统信息 性能监视器 事件查看器 服务
自动 手动 已禁用 正在运行 已停止 正在连接 已连接 未连接 正在下载 已暂停 等待中 失败 成功 警告 错误
文件 编辑 查看 插入 格式 工具 窗口 帮助 选项 首选项 设置 搜索 筛选 排序 复制 粘贴 剪切 撤销 重做 全选""".split()
ZH_SENT = [
    "远程管理你的电脑，即使它没有联网也可以操作",
    "此操作将永久删除所选文件，是否继续？",
    "系统检测到新的显示器，分辨率已自动调整为 1920×1080",
    "正在准备安装更新，请不要关闭计算机",
    "键盘布局决定了发送到目标设备的键码",
    "虚拟光驱已挂载 ubuntu-24.04-desktop-amd64.iso",
    "上次登录时间：2026年12月9日 星期三 18:42",
    "网络连接已断开，请检查网线或无线网络设置",
    "固件版本 v1.0.0 已是最新，无需更新",
    "请输入管理员密码以继续安装",
    "该文件可能来自不受信任的来源，打开前请确认",
    "共 128 个项目，已选择 3 个项目，大小 4.62 GB",
    "温度：CPU 52°C，主板 38°C，风扇转速 1250 RPM",
    "按 F2 进入设置，按 F12 选择启动设备",
    "正在扫描磁盘错误，此过程可能需要几分钟",
    "你的设备需要重新启动以完成更新安装",
    "已为当前用户启用远程协助连接",
    "存储空间不足，建议清理临时文件和回收站",
    "同步已完成，最后同步于 3 分钟前",
    "检测到异常登录，请修改密码并开启两步验证",
]
ZH_TC = ["設定", "顯示器", "網路和網際網路", "藍牙和其他裝置", "個人化", "應用程式", "帳戶", "時間與語言",
         "隱私權與安全性", "系統更新已完成，請重新啟動電腦", "檔案總管", "工作管理員", "裝置管理員",
         "目前沒有可用的更新", "正在下載更新，已完成 45%", "確定", "取消", "套用", "說明", "關閉"]
EN_UI = """General Display Sound Notifications Power Storage Multitasking Activation Troubleshoot Recovery
Network Internet Bluetooth Devices Personalization Apps Accounts Time Language Gaming Accessibility
Privacy Security Update OK Cancel Apply Save Delete Rename Open Close Back Next Finish Install Uninstall
Settings Search Filter Sort Copy Paste Undo Redo Options Preferences Help Advanced Properties""".split()
EN_SENT = [
    "Manage any PC remotely, even before the operating system boots",
    "Mount an ISO image and boot the target from it",
    "The keyboard layout determines which key codes are sent",
    "Your device needs to restart to finish installing updates",
    "Press F2 to enter Setup, F12 for the boot menu",
    "Connection lost. Check the network cable and try again.",
    "Last login: Wed Dec  9 18:42:07 2026 from 192.168.1.23",
    "Free space: 12.4 GB of 476.9 GB (NTFS)",
    "Secure Boot is enabled. TPM 2.0 detected.",
    "Downloading firmware update 1.0.0 (37%)",
    "This action cannot be undone. Delete 3 items permanently?",
    "Signed in as admin@example.com",
]
PATHS = ["/usr/share/leafkvm/ocr/det.rknn", "C:\\Users\\admin\\Downloads\\setup.exe", "~/projects/leafkvm/README.md",
         "/var/log/syslog", "D:\\Games\\Steam\\steamapps\\common", "/etc/systemd/system/leafkvm.service",
         "https://192.168.1.100/api/status", "ubuntu-24.04.1-desktop-amd64.iso", "config.yaml", "build-2026-12-09.log"]
LOG = [
    "usb 1-1: new high-speed USB device number 4 using xhci_hcd",
    "EXT4-fs (mmcblk1p3): mounted filesystem with ordered data mode",
    "rknpu 22000000.npu: RKNPU: rknpu iommu is enabled, using iommu mode",
    "eth0: Link is Up - 1Gbps/Full - flow control rx/tx",
    "systemd[1]: Started leafkvm-server.service - LeafKVM server.",
    "kernel: hid-generic 0003:1D6B:0104.0001: input,hidraw0: USB HID v1.01 Keyboard",
    "audit: type=1400 audit(1796815584.106:42): apparmor=\"STATUS\" operation=\"profile_load\"",
    "nvme nvme0: 8/0/0 default/read/poll queues",
    "Bluetooth: hci0: Firmware revision 0.1 build 34 week 12 2024",
    "wlan0: authenticate with 02:1a:2b:3c:4d:5e (try 1/3)",
    "[drm] Initialized rockchip 1.0.0 20140818 for display-subsystem on minor 0",
    "sd 0:0:0:0: [sda] 976773168 512-byte logical blocks: (500 GB/466 GiB)",
]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def face(name, file):
    return f"@font-face{{font-family:'{name}';src:url('file://{FONTS / file}')}}"


FACES = "".join([
    face("SC", "NotoSansSC.ttf"), face("SerifSC", "NotoSerifSC.ttf"), face("TC", "NotoSansTC.ttf"),
    face("Kai", "LXGWWenKaiTC.ttf"), face("Zcool", "ZCOOLXiaoWei.ttf"), face("Roboto", "Roboto.ttf"),
    face("NotoLat", "NotoSans.ttf"), face("JB", "JetBrainsMono.ttf"), face("SCP", "SourceCodePro.ttf"),
])
BASE = f"""<style>{FACES}
*{{white-space:nowrap;box-sizing:border-box}} body{{margin:0;width:1920px;height:1080px;overflow:hidden}}
.t{{display:block}} .row{{display:flex;align-items:center}}</style>"""


def pick(lst, n):
    return [R.choice(lst) for _ in range(n)]


def num():
    return R.choice([f"{R.randint(1, 999)} KB", f"{R.uniform(0.1, 99):.1f} MB", f"{R.uniform(1, 500):.2f} GB",
                     f"2026/{R.randint(1, 12)}/{R.randint(1, 28)} {R.randint(0, 23):02d}:{R.randint(0, 59):02d}",
                     f"{R.randint(0, 100)}%", f"v{R.randint(1, 9)}.{R.randint(0, 20)}.{R.randint(0, 9)}"])


def settings(theme, lang, font):
    bg, fg, panel, muted, accent = (("#f3f3f3", "#1b1b1b", "#ffffff", "#5f5f5f", "#0067c0") if theme == "light"
                                    else ("#202020", "#f0f0f0", "#2b2b2b", "#a0a0a0", "#4cc2ff"))
    ui, sent = (ZH_UI, ZH_SENT) if lang == "zh" else (EN_UI, EN_SENT)
    side = "".join(f"<span class=t style='padding:9px 14px;font-size:14px;{('background:'+panel+';border-radius:6px') if i == 2 else ''}'>{esc(x)}</span>"
                   for i, x in enumerate(pick(ui, 13)))
    cards = "".join(f"""<div style='background:{panel};border-radius:8px;padding:14px 18px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center'>
      <div><span class=t style='font-size:14px'>{esc(R.choice(ui))}</span><span class=t style='font-size:12px;color:{muted};margin-top:3px'>{esc(R.choice(sent))}</span></div>
      <span class=t style='font-size:13px;color:{accent}'>{esc(R.choice(ui))}</span></div>""" for _ in range(11))
    return f"""{BASE}<body style="background:{bg};color:{fg};font-family:{font}">
    <div class=row style='height:40px;padding:0 16px;font-size:12px;color:{muted}'><span class=t>{esc(R.choice(ui))}</span></div>
    <div style='display:flex'><div style='width:300px;padding:10px 12px'>{side}</div>
    <div style='flex:1;padding:10px 40px'><span class=t style='font-size:28px;font-weight:600;margin:8px 0 18px'>{esc(R.choice(ui))}</span>{cards}</div></div></body>"""


def article(font, serif):
    paras = "".join(f"<span class=t style='font-size:{R.choice([16, 17, 18])}px;margin:10px 0;line-height:1.6'>{esc(R.choice(ZH_SENT))}{esc(R.choice(ZH_SENT))}</span>"
                    for _ in range(14))
    return f"""{BASE}<body style="background:#fff;color:#222;font-family:{serif}">
    <div class=row style='height:56px;padding:0 60px;border-bottom:1px solid #eee;font-family:{font};font-size:15px;gap:28px'>
    <b class=t style='font-size:20px;color:#c00'>新闻</b>{''.join(f"<span class=t>{esc(x)}</span>" for x in pick(ZH_UI, 8))}</div>
    <div style='padding:24px 360px'><span class=t style='font-size:34px;font-weight:700'>{esc(R.choice(ZH_SENT))}</span>
    <span class=t style='font-size:13px;color:#888;margin:10px 0 18px;font-family:{font}'>{esc(R.choice(ZH_SENT))} · {num()}</span>{paras}</div></body>"""


def docs_en():
    code = "".join(f"<span class=t style='font-family:JB;font-size:13px;color:#24292f'>{esc(x)}</span>"
                   for x in ["$ leafmcp login --url https://192.168.1.50", "$ claude mcp add leafkvm -- leafmcp serve",
                             "cargo build --release --target aarch64-unknown-linux-gnu", "export LEAFKVM_URL=https://kvm.local"])
    paras = "".join(f"<span class=t style='font-size:15px;margin:9px 0'>{esc(R.choice(EN_SENT))}. {esc(R.choice(EN_SENT))}.</span>" for _ in range(10))
    return f"""{BASE}<body style="background:#fff;color:#1f2328;font-family:NotoLat">
    <div class=row style='height:60px;padding:0 32px;border-bottom:1px solid #ddd;gap:24px;font-size:14px'><b class=t style='font-size:19px'>LeafKVM Docs</b>{''.join(f"<span class=t>{x}</span>" for x in pick(EN_UI, 7))}</div>
    <div style='display:flex'><div style='width:280px;padding:20px'>{''.join(f"<span class=t style='padding:6px 0;font-size:14px'>{x}</span>" for x in pick(EN_UI, 16))}</div>
    <div style='padding:24px 40px;width:1100px'><span class=t style='font-size:32px;font-weight:700'>Getting started</span>{paras}
    <div style='background:#f6f8fa;border-radius:6px;padding:12px 16px;margin-top:12px'>{code}</div></div></div></body>"""


def file_manager():
    rows = "".join(f"""<div class=row style='height:28px;font-size:13px;{'background:#cce8ff' if i == 3 else ''}'>
      <span class=t style='width:520px;padding-left:12px'>{esc(R.choice(ZH_UI + EN_UI))}{R.choice(['.docx', '.pdf', '.png', '.zip', '.iso', '', '.txt', '.mp4'])}</span>
      <span class=t style='width:220px'>{num()}</span><span class=t style='width:160px'>{esc(R.choice(['文件夹', 'PDF 文档', 'PNG 图片', '压缩文件', '光盘映像文件', '文本文档']))}</span>
      <span class=t style='width:140px;text-align:right'>{num()}</span></div>""" for i in range(30))
    tree = "".join(f"<span class=t style='padding:5px 0 5px {R.choice([10, 26, 42])}px;font-size:13px'>{esc(x)}</span>" for x in pick(ZH_UI, 24))
    return f"""{BASE}<body style="background:#fff;color:#1b1b1b;font-family:SC">
    <div class=row style='height:44px;padding:0 12px;gap:18px;font-size:13px;background:#f3f3f3'>{''.join(f"<span class=t>{x}</span>" for x in pick(ZH_UI, 9))}</div>
    <div class=row style='height:36px;padding:0 12px;font-size:13px;border-bottom:1px solid #ddd'><span class=t>{esc(R.choice(PATHS))}</span></div>
    <div style='display:flex'><div style='width:280px;padding:8px;border-right:1px solid #eee'>{tree}</div><div style='flex:1;padding:6px'>{rows}</div></div>
    <div class=row style='position:absolute;top:1052px;height:28px;padding:0 12px;font-size:12px;color:#555'><span class=t>{esc(ZH_SENT[11])}</span></div></body>"""


def spreadsheet():
    head = "".join(f"<span class=t style='width:150px;font-size:12px;padding:3px 6px;border:1px solid #ccc;background:#f3f3f3'>{c}</span>" for c in "ABCDEFGHIJKL")
    rows = "".join("<div class=row>" + f"<span class=t style='width:40px;font-size:12px;padding:3px;background:#f3f3f3;border:1px solid #ccc'>{i + 1}</span>" + "".join(
        f"<span class=t style='width:150px;font-size:12px;padding:3px 6px;border:1px solid #e2e2e2'>{esc(R.choice([num(), str(R.randint(0, 99999)), R.choice(ZH_UI), f'{R.uniform(-999, 999):.2f}']))}</span>"
        for _ in range(12)) + "</div>" for i in range(42))
    return f"""{BASE}<body style="background:#fff;color:#111;font-family:SC"><div class=row style='height:36px;padding-left:40px'>{head}</div>{rows}</body>"""


def terminal(font, size, fg, bg, lines, prompt):
    body = "".join(f"<span class=t style='font-size:{size}px;line-height:1.35'>{esc(l)}</span>" for l in lines)
    return f"""{BASE}<body style="background:{bg};color:{fg};font-family:{font};padding:8px 12px"><span class=t style='font-size:{size}px'>{esc(prompt)}</span>{body}</body>"""


def dmesg_lines(n):
    t = 0.0
    out = []
    for _ in range(n):
        t += R.uniform(0.0001, 0.9)
        out.append(f"[{t:12.6f}] {R.choice(LOG)}")
    return out


def ls_lines(n):
    return [f"-rw-r--r-- 1 user user {R.randint(100, 9999999):>9} Dec  {R.randint(1, 9)} {R.randint(0, 23):02d}:{R.randint(0, 59):02d} {R.choice(PATHS).split('/')[-1].split(chr(92))[-1]}" for _ in range(n)]


def code_editor():
    src = ["use std::time::Instant;", "", "fn main() -> Result<()> {", "    let start = Instant::now();",
           "    let model = Runtime::open()?.load(&bytes)?;", "    for tile in origins(height) {",
           "        model.run()?; // NPU", "        let output = model.output_native(0).unwrap();",
           "    }", "    println!(\"elapsed {:?}\", start.elapsed());", "    Ok(())", "}"]
    lines = "".join(f"<div class=row><span class=t style='width:60px;color:#6e7681;text-align:right;padding-right:16px;font-size:14px'>{i + 1}</span><span class=t style='font-size:14px;color:{R.choice(['#e6edf3', '#ff7b72', '#79c0ff', '#a5d6ff', '#d2a8ff'])}'>{esc(src[i % len(src)]) or '&nbsp;'}</span></div>"
                    for i in range(48))
    tabs = "".join(f"<span class=t style='padding:8px 16px;font-size:13px;color:#c9d1d9'>{x}</span>" for x in ["main.rs", "lib.rs", "Cargo.toml", "README.md"])
    tree = "".join(f"<span class=t style='padding:4px 18px;font-size:13px;color:#c9d1d9'>{x}</span>" for x in ["src", "main.rs", "lib.rs", "recognition.rs", "Cargo.toml", "Cargo.lock", "README.md", "build.sh", "target"])
    return f"""{BASE}<body style="background:#0d1117;font-family:JB"><div style='display:flex'><div style='width:260px;background:#010409;height:1080px;padding-top:12px;font-family:SC'>{tree}</div>
    <div style='flex:1'><div class=row style='background:#010409'>{tabs}</div><div style='padding-top:6px'>{lines}</div></div></div></body>"""


def bios(bg, fg, hi):
    items = [("System Time", "[18:42:07]"), ("System Date", "[Wed 12/09/2026]"), ("BIOS Version", "F12c"),
             ("Processor Type", "AMD Ryzen 7 5800X 8-Core Processor"), ("Total Memory", "32768 MB"),
             ("Boot Mode", "[UEFI]"), ("Secure Boot", "[Enabled]"), ("Fast Boot", "[Disabled]"),
             ("SATA Mode", "[AHCI]"), ("Boot Option #1", "[Windows Boot Manager]"), ("Boot Option #2", "[UEFI: LeafKVM Virtual CD]"),
             ("CSM Support", "[Disabled]"), ("Fan Control", "[Silent]")]
    rows = "".join(f"<div class=row style='height:34px'><span class=t style='width:520px;font-size:20px'>{a}</span><span class=t style='font-size:20px;color:{hi}'>{b}</span></div>" for a, b in items)
    keys = "".join(f"<span class=t style='font-size:18px;margin-right:36px'>{k}</span>" for k in ["F1: Help", "F5: Optimized Defaults", "F10: Save & Exit", "ESC: Exit", "↑↓: Select Item"])
    return f"""{BASE}<body style="background:{bg};color:{fg};font-family:'DejaVu Sans Mono'">
    <div class=row style='height:60px;justify-content:center;font-size:24px'><span class=t>Aptio Setup Utility - Copyright (C) 2026</span></div>
    <div class=row style='gap:40px;padding-left:120px;font-size:20px'>{''.join(f"<span class=t>{x}</span>" for x in ['Main', 'Advanced', 'Boot', 'Security', 'Save & Exit'])}</div>
    <div style='padding:40px 160px'>{rows}</div><div class=row style='position:absolute;top:1000px;padding-left:160px'>{keys}</div></body>"""


def installer():
    opts = "".join(f"<div class=row style='margin:10px 0'><span style='width:18px;height:18px;border:2px solid #666;border-radius:50%;margin-right:12px'></span><span class=t style='font-size:16px'>{esc(x)}</span></div>"
                   for x in ["Erase disk and install Ubuntu", "Install Ubuntu alongside Windows Boot Manager", "Something else", "Encrypt the new Ubuntu installation for security"])
    return f"""{BASE}<body style="background:#2c001e;font-family:Roboto"><div style='margin:140px auto;width:1100px;background:#fafafa;border-radius:10px;padding:40px 50px;color:#111'>
    <span class=t style='font-size:30px;font-weight:600'>Installation type</span><span class=t style='font-size:16px;color:#555;margin:14px 0 24px'>This computer currently has Windows Boot Manager on it. What would you like to do?</span>
    {opts}<span class=t style='font-size:14px;color:#777;margin-top:20px'>Warning: This will delete all your programs, documents, photos, music, and any other files in all operating systems.</span>
    <div class=row style='justify-content:flex-end;gap:14px;margin-top:40px'>{''.join(f"<span class=t style='padding:10px 26px;border:1px solid #bbb;border-radius:6px;font-size:15px'>{x}</span>" for x in ['Quit', 'Back', 'Install Now'])}</div></div>
    <div class=row style='position:absolute;top:1040px;left:40px;color:#ddd;font-size:14px'><span class=t>Ubuntu 24.04.1 LTS</span></div></body>"""


def login():
    return f"""{BASE}<body style="background:linear-gradient(135deg,#1e3c72,#2a5298);font-family:SC;color:#fff">
    <div style='margin:220px auto;width:460px;background:rgba(255,255,255,.12);border-radius:12px;padding:40px'>
    <span class=t style='font-size:30px;text-align:center'>LeafKVM 管理控制台</span><span class=t style='font-size:14px;text-align:center;margin:10px 0 30px;color:#cfd8ff'>{esc(ZH_SENT[0])}</span>
    <span class=t style='font-size:14px;margin:6px 0'>用户名 Username</span><div style='background:#fff;color:#333;border-radius:6px;padding:10px;font-size:15px'><span class=t>admin</span></div>
    <span class=t style='font-size:14px;margin:16px 0 6px'>密码 Password</span><div style='background:#fff;color:#999;border-radius:6px;padding:10px;font-size:15px'><span class=t>请输入密码</span></div>
    <div style='margin-top:26px;background:#3b82f6;border-radius:6px;padding:12px;text-align:center;font-size:16px'><span class=t>登录 Sign in</span></div>
    <span class=t style='font-size:12px;margin-top:20px;color:#cfd8ff;text-align:center'>忘记密码？ · Forgot password? · v1.0.0</span></div></body>"""


def desktop():
    icons = []
    names = ["回收站", "此电脑", "Google Chrome", "Visual Studio Code", "微信", "腾讯会议", "Steam", "QQ音乐", "Telegram",
             "原神", "米哈游启动器", "PEAK", "Cheat Engine", "雷神加速器", "SpaceSniffer", "fps_config", "unlockfps", "wsl"]
    for i, n in enumerate(names):
        x, y = 12 + (i // 8) * 96, 12 + (i % 8) * 116
        parts = [n[:7], n[7:]] if len(n) > 7 and " " not in n else n.split(" ", 1) if " " in n else [n]
        lab = "".join(f"<span class=t style='font-size:12px;color:#fff;text-shadow:0 1px 2px #000;text-align:center'>{esc(p)}</span>" for p in parts if p)
        icons.append(f"<div style='position:absolute;left:{x}px;top:{y}px;width:84px;text-align:center'><div style='width:48px;height:48px;margin:0 auto 6px;border-radius:10px;background:hsl({R.randint(0, 359)},60%,55%)'></div>{lab}</div>")
    task = "".join(f"<div style='width:28px;height:28px;margin:0 8px;border-radius:6px;background:hsl({R.randint(0, 359)},55%,55%)'></div>" for _ in range(9))
    return f"""{BASE}<body style="background:radial-gradient(circle at 70% 40%,#7fd3e6,#3a6f8f 40%,#1d2a36 80%);font-family:SC">{''.join(icons)}
    <div class=row style='position:absolute;top:1032px;width:1920px;height:48px;background:rgba(32,32,32,.92);justify-content:center'>
    <div class=row style='width:260px;height:34px;background:#3a3a3a;border-radius:17px;padding-left:16px;color:#ddd;font-size:14px;margin-right:12px'><span class=t>搜索</span></div>{task}</div>
    <div style='position:absolute;top:1038px;left:1820px;color:#fff;font-size:12px;text-align:right'><span class=t>18:56</span><span class=t>2026/12/9</span></div>
    <div style='position:absolute;top:1046px;left:1740px;color:#fff;font-size:13px' class=row><span class=t style='margin-right:14px'>英</span><span class=t>拼</span></div></body>"""


def chat():
    msgs = []
    for i in range(14):
        me = i % 3 == 1
        msgs.append(f"""<div style='display:flex;flex-direction:column;align-items:{'flex-end' if me else 'flex-start'};margin:8px 0'>
          <span class=t style='font-size:12px;color:#888'>{'我' if me else R.choice(['张三', '李四', 'Alice', '王五'])} {R.randint(8, 23)}:{R.randint(0, 59):02d}</span>
          <div style='background:{'#95ec69' if me else '#fff'};border-radius:6px;padding:9px 12px;margin-top:4px;font-size:15px'><span class=t>{esc(R.choice(ZH_SENT))}</span></div></div>""")
    conv = "".join(f"<div style='padding:12px 16px;border-bottom:1px solid #e5e5e5'><span class=t style='font-size:15px'>{esc(R.choice(['张三', '李四', '项目群', '文件传输助手', 'Alice', '运维值班']))}</span><span class=t style='font-size:12px;color:#999;margin-top:4px'>{esc(R.choice(ZH_SENT)[:16])}</span></div>" for _ in range(13))
    return f"""{BASE}<body style="background:#f5f5f5;font-family:Kai;color:#111"><div style='display:flex'><div style='width:320px;background:#ebebeb;height:1080px'>{conv}</div>
    <div style='flex:1;padding:20px 40px'>{''.join(msgs)}</div></div></body>"""


def mixed_sizes():
    out = "".join(f"<span class=t style='font-size:{s}px;margin:{max(4, s // 3)}px 0;font-family:{f}'>{esc(R.choice(ZH_SENT + EN_SENT))}</span>"
                  for s, f in [(40, 'SC'), (32, 'Zcool'), (26, 'SerifSC'), (22, 'Roboto'), (18, 'SC'), (16, 'Kai'), (14, 'SC'), (13, 'NotoLat'),
                               (12, 'SC'), (11, 'Roboto'), (10, 'SC'), (10, 'NotoLat'), (9, 'SC'), (14, 'TC'), (20, 'JB'), (12, 'SCP')])
    return f"""{BASE}<body style="background:#fffef8;color:#222;padding:30px 80px">{out}</body>"""


def traditional():
    side = "".join(f"<span class=t style='padding:9px 14px;font-size:15px'>{x}</span>" for x in ZH_TC[:9])
    body = "".join(f"<span class=t style='font-size:15px;margin:12px 0'>{x}</span>" for x in ZH_TC[9:] * 2)
    return f"""{BASE}<body style="background:#f9f9f9;color:#222;font-family:TC"><div style='display:flex'><div style='width:300px;padding:20px'>{side}</div><div style='padding:30px'>{body}</div></div></body>"""


def low_contrast():
    blocks = "".join(f"<div style='display:inline-block;margin:12px;padding:14px 22px;border-radius:8px;background:{bg}'><span class=t style='font-size:{fs}px;color:{fg}'>{esc(R.choice(ZH_UI + EN_UI))} {esc(R.choice(ZH_UI))}</span></div>"
                     for bg, fg, fs in [("#e8e8e8", "#9a9a9a", 15), ("#0067c0", "#ffffff", 14), ("#ffcc00", "#333", 14), ("#c42b1c", "#fff", 13), ("#2d2d2d", "#8a8a8a", 14),
                                        ("#f0f8ff", "#7aa7d6", 15), ("#14532d", "#86efac", 14), ("#fafafa", "#c0c0c0", 16), ("#1e1e1e", "#4fc1ff", 13), ("#ddd", "#666", 12)] * 3)
    return f"""{BASE}<body style="background:#f4f4f4;font-family:SC;padding:30px"><div style='display:flex;flex-wrap:wrap;width:1860px'>{blocks}</div></body>"""


def email():
    rows = "".join(f"""<div style='padding:10px 16px;border-bottom:1px solid #eee;{'font-weight:600' if i % 4 == 0 else ''}'><div class=row style='justify-content:space-between'>
      <span class=t style='font-size:14px'>{esc(R.choice(['GitHub', '张三', 'Alice Chen', 'no-reply@example.com', '运维团队', 'Crowd Supply']))}</span><span class=t style='font-size:12px;color:#888'>{num()}</span></div>
      <span class=t style='font-size:13px;margin-top:3px'>{esc(R.choice(ZH_SENT + EN_SENT))}</span></div>""" for i in range(18))
    return f"""{BASE}<body style="background:#fff;font-family:NotoLat,SC;color:#222"><div style='display:flex'><div style='width:240px;background:#f3f6fb;height:1080px;padding:20px'>
    {''.join(f"<span class=t style='padding:8px 6px;font-size:14px'>{x}</span>" for x in ['收件箱 Inbox', '已发送 Sent', '草稿 Drafts', '垃圾邮件 Spam', '已删除 Trash', '归档 Archive'])}</div>
    <div style='width:620px;border-right:1px solid #eee'>{rows}</div><div style='padding:30px;width:900px'><span class=t style='font-size:24px'>{esc(EN_SENT[3])}</span>
    {''.join(f"<span class=t style='font-size:15px;margin:12px 0'>{esc(R.choice(EN_SENT + ZH_SENT))}</span>" for _ in range(9))}</div></div></body>"""


def status_small():
    bars = "".join(f"<div class=row style='height:22px;gap:26px;padding:0 10px;background:{bg};color:{fg};font-size:11px'>{''.join(f'<span class=t>{esc(x)}</span>' for x in pick(EN_UI + ZH_UI, 12))}</div>"
                   for bg, fg in [("#007acc", "#fff"), ("#f3f3f3", "#333"), ("#252526", "#ccc"), ("#fff", "#555")] * 6)
    return f"""{BASE}<body style="background:#fff;font-family:SC">{bars}<div style='padding:20px'>{''.join(f"<span class=t style='font-size:10px;margin:4px 0;color:#444'>{esc(R.choice(LOG + EN_SENT + ZH_SENT))}</span>" for _ in range(40))}</div></body>"""


PAGES = {
    "settings-zh-light": lambda: settings("light", "zh", "SC"),
    "settings-zh-dark": lambda: settings("dark", "zh", "SC"),
    "settings-en-light": lambda: settings("light", "en", "Roboto"),
    "article-zh": lambda: article("SC", "SerifSC"),
    "docs-en": docs_en,
    "file-manager-zh": file_manager,
    "spreadsheet": spreadsheet,
    "terminal-dmesg": lambda: terminal("JB", 14, "#d0d0d0", "#101010", dmesg_lines(44), "root@leafkvm:~# dmesg | tail -n 44"),
    "terminal-ls-small": lambda: terminal("SCP", 12, "#33ff66", "#000", ls_lines(58), "user@workstation:~/Downloads$ ls -l"),
    "code-editor-dark": code_editor,
    "bios-blue": lambda: bios("#0000aa", "#ffffff", "#ffff55"),
    "bios-gray": lambda: bios("#c0c0c0", "#0000aa", "#000000"),
    "installer-en": installer,
    "login-zh": login,
    "desktop-icons": desktop,
    "chat-zh-kai": chat,
    "mixed-sizes": mixed_sizes,
    "traditional-zh": traditional,
    "low-contrast": low_contrast,
    "email-client": email,
    "status-small": status_small,
}

GT_JS = """() => {
  const out = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const n = walker.currentNode; const text = n.textContent.replace(/\\u00a0/g, ' ').trim();
    if (!text) continue;
    const r = document.createRange(); r.selectNodeContents(n);
    const rects = Array.from(r.getClientRects()).filter(b => b.width > 1 && b.height > 1);
    if (rects.length !== 1) continue;
    const b = rects[0];
    if (b.right < 0 || b.bottom < 0 || b.left > 1920 || b.top > 1080) continue;
    const st = getComputedStyle(n.parentElement);
    out.push({text, box: [b.left, b.top, b.right, b.bottom].map(v => Math.round(v * 10) / 10), font_px: parseFloat(st.fontSize)});
  }
  return out;
}"""

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    for name, make in PAGES.items():
        html = OUT / f"{name}.html"
        html.write_text(make(), encoding="utf-8")
        page.goto(html.as_uri())
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(200)
        page.screenshot(path=str(OUT / f"{name}.png"))
        lines = page.evaluate(GT_JS)
        (OUT / f"{name}.gt.json").write_text(json.dumps({"lines": lines}, ensure_ascii=False, indent=0), encoding="utf-8")
        html.unlink()
        print(name, len(lines), "lines")
    browser.close()
