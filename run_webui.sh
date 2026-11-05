#!/bin/zsh
# OpenISClaw Web UI 启动包装脚本
#
# 为什么要包装：launchd 的 plist 不方便安全地注入 API key，
# 而 Web UI 需要 OPENAI_API_KEY 才能进入 Direct API 模式。
# 这里从 ~/.openclaw/.env 读取并导出，密钥不落在 plist 里。
set -e

cd /Users/wanzhengyu/myclawapps/OpenISClaw

# 从 ~/.openclaw/.env 读取 OPENAI_API_KEY（文件不存在时安全跳过）
if [[ -f ~/.openclaw/.env ]]; then
  set -a
  source ~/.openclaw/.env
  set +a
fi

export OPENCLAW_SKILLS_BASE=/Users/wanzhengyu/myclawapps/OpenISClaw/skills
export USER_PROJECT_ROOT=/Users/wanzhengyu/myclawapps/OpenISClaw
export USER_DATA_DIR=/Users/wanzhengyu/myclawapps/OpenISClaw/user_data
export USER_OUTPUT_DIR=/Users/wanzhengyu/myclawapps/OpenISClaw/user_output
# PATH 必须包含 ~/.npm-global/bin —— openclaw CLI 在那里。
# 缺了它，server.py 的 check_openclaw() 探测不到 OpenClaw Gateway，
# 会回退到"直连 OpenAI API"模式，而这台机器并没有 OPENAI_API_KEY，
# 结果就是 LLM 功能全废（health 报 "error: OPENAI_API_KEY not set"）。
export PATH="/Users/wanzhengyu/.npm-global/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

# 用 venv 的解释器：matplotlib 装在 .venv 里（系统 python 受 PEP 668 保护装不了），
# 技能脚本通过 sys.executable 继承同一个解释器，保证依赖一致。
#
# 本地地址绕过代理。
# macOS 的“系统代理”设置会被 Python 的 urllib/openai/httpx 读取
#（curl 不读 —— 于是同一台机器上 curl 通、Python 不通，
#  很容易误判成“服务坏了”）。如果系统代理开着但代理程序没在跑
#（Clash 之类被关了但设置还留着），连 localhost 的请求也会被送到
# 那个不存在的代理 → 502 Bad Gateway → 所有技能全挂。
# no_proxy 会覆盖系统代理设置，对 127.0.0.1/localhost 直接直连。
export no_proxy="localhost,127.0.0.1,::1"
export NO_PROXY="localhost,127.0.0.1,::1"

exec /Users/wanzhengyu/myclawapps/OpenISClaw/.venv/bin/python web-ui/server.py --port 8000
