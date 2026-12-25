#!/usr/bin/env bash
# 枝江数据库 — Ubuntu 22.04/24.04 云端公网 API 服务一键部署脚本
# 用法（在服务器上以 root 运行）：
#   bash /opt/zhijiang/scripts/deploy_cloud.sh
# 或首次直接：
#   curl -fsSL https://raw.githubusercontent.com/RicojrH/zhijiang-database/main/scripts/deploy_cloud.sh | sudo bash

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/RicojrH/zhijiang-database.git}"
APP_DIR="${APP_DIR:-/opt/zhijiang}"
WORKERS="${WORKERS:-2}"

if [ "$(id -u)" -ne 0 ]; then
  echo "请使用 root 或 sudo 运行本脚本"
  exit 1
fi

echo "==> [1/7] 检查并配置 2G Swap（防止小内存机器 OOM）"
if ! swapon --show | grep -q '/swapfile'; then
  if [ ! -f /swapfile ]; then
    fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048
    chmod 600 /swapfile
    mkswap /swapfile
  fi
  swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "==> [2/7] 安装基础依赖 (git / python3-venv / nginx)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git python3 python3-venv python3-pip curl nginx

echo "==> [3/7] 拉取或更新仓库到 ${APP_DIR}"
if [ -d "${APP_DIR}/.git" ]; then
  git -C "${APP_DIR}" pull --ff-only
else
  mkdir -p "${APP_DIR}"
  git clone "${REPO_URL}" "${APP_DIR}"
fi
mkdir -p "${APP_DIR}/data"

echo "==> [4/7] 安装 Python 轻量运行环境"
if [ ! -d "${APP_DIR}/.venv" ]; then
  python3 -m venv "${APP_DIR}/.venv"
fi
"${APP_DIR}/.venv/bin/pip" install --upgrade pip -q
"${APP_DIR}/.venv/bin/pip" install -r "${APP_DIR}/requirements.txt" -q

echo "==> [5/7] 检查并解压数据库文件"
if [ -f "${APP_DIR}/data/zhijiang_subtitles.db.tar.gz" ]; then
  echo "    发现压缩包，正在解压到 ${APP_DIR}/data/zhijiang_subtitles.db ..."
  tar -xzf "${APP_DIR}/data/zhijiang_subtitles.db.tar.gz" -C "${APP_DIR}/data"
  rm -f "${APP_DIR}/data/zhijiang_subtitles.db.tar.gz"
  echo "    解压完成并已清理压缩包。"
elif [ -f "${APP_DIR}/data/zhijiang_subtitles.db" ]; then
  echo "    已检测到现有数据库 ${APP_DIR}/data/zhijiang_subtitles.db"
else
  echo "    [提示] 尚未上传数据库文件，服务将先以空库启动；上传解压后执行 systemctl restart zhijiang-api 即可生效。"
fi

echo "==> [6/7] 配置并启动 systemd 只读后端服务 (zhijiang-api)"
cat > /etc/systemd/system/zhijiang-api.service <<EOF
[Unit]
Description=Zhijiang Subtitle Corpus Public API
After=network.target

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
Environment="ZJ_ENABLE_ADMIN=0"
Environment="ZJ_SERVE_FRONTEND=1"
Environment="ZJ_DB_PATH=${APP_DIR}/data/zhijiang_subtitles.db"
Environment="ZJ_CORS_ORIGINS=*"
Environment="ZJ_GITHUB_URL=https://github.com/RicojrH/zhijiang-database"
ExecStart=${APP_DIR}/.venv/bin/uvicorn backend.app:public_app --host 127.0.0.1 --port 8000 --workers ${WORKERS}
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable zhijiang-api
systemctl restart zhijiang-api

echo "==> [7/7] 配置 Nginx 80 端口反向代理（开启 gzip 压缩与基础限流防爬）"
cat > /etc/nginx/conf.d/zhijiang_ratelimit.conf <<'EOF'
# 单 IP 限流与并发连接限制（按真实来源 IP 计费；本机回环不限流）
geo $zj_is_local {
    default 0;
    127.0.0.1/32 1;
    ::1/128 1;
}

map $zj_is_local $zj_limit_key {
    1 "";
    0 $binary_remote_addr;
}

# 拦截明显用于批量抓取数据接口的脚本/爬虫/极简伪造 UA
map $http_user_agent $zj_bad_scraper_ua {
    default 0;
    "" 1;
    "~*^Mozilla/[45]\.0$" 1;
    "~*(scrapy|python-requests|python-urllib|python-httpx|aiohttp|pycurl|curl/|wget/|go-http-client|okhttp|node-fetch|axios/|headlesschrome|phantomjs|selenium|playwright|puppeteer|gptbot|claudebot|ccbot|bytespider|amazonbot|petalbot|semrush|ahrefs|mj12bot|zgrab|masscan|nmap|nikto|sqlmap|censys)" 1;
}

limit_req_zone $zj_limit_key zone=zj_search_zone:10m rate=5r/s;
limit_req_zone $zj_limit_key zone=zj_api_zone:10m rate=10r/s;
limit_conn_zone $zj_limit_key zone=zj_conn_zone:10m;
EOF

cat > /etc/nginx/sites-available/zhijiang <<'EOF'
server {
    listen 80 default_server;
    listen [::]:80 default_server;
    server_name _;

    server_tokens off;
    limit_req_status 429;
    limit_conn_status 429;
    limit_conn zj_conn_zone 40;

    gzip on;
    gzip_min_length 512;
    gzip_comp_level 5;
    gzip_types text/plain text/css application/json application/javascript text/xml application/xml;

    # 核心数据检索 / 字幕上下文 / 视频列表接口：叠加网关限流 + 爬虫 UA 拦截
    location ~ ^/api/v1/(search|videos) {
        default_type application/json;
        set $zj_block_flag "";
        if ($zj_is_local = 0) {
            set $zj_block_flag "A";
        }
        if ($zj_bad_scraper_ua = 1) {
            set $zj_block_flag "${zj_block_flag}B";
        }
        if ($zj_block_flag = "AB") {
            return 403 '{"detail":"Automated scraping blocked"}';
        }

        limit_req zone=zj_search_zone burst=40 nodelay;
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 30s;
    }

    location /api/v1/ {
        limit_req zone=zj_api_zone burst=60 nodelay;
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 30s;
    }

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 30s;
    }
}
EOF

rm -f /etc/nginx/sites-enabled/default
ln -sf /etc/nginx/sites-available/zhijiang /etc/nginx/sites-enabled/zhijiang

# 将 Nginx 日志保留周期由默认 14 天延长至 365 天（按日期归档 + gzip 压缩，全年约 ~55MB），支撑月报与年报统计
cat > /etc/logrotate.d/nginx <<'EOF'
/var/log/nginx/*.log {
	daily
	missingok
	rotate 365
	dateext
	dateformat -%Y%m%d
	compress
	delaycompress
	notifempty
	create 0640 www-data adm
	sharedscripts
	prerotate
		if [ -d /etc/logrotate.d/httpd-prerotate ]; then \
			run-parts /etc/logrotate.d/httpd-prerotate; \
		fi \
	endscript
	postrotate
		invoke-rc.d nginx rotate >/dev/null 2>&1
	endscript
}
EOF

nginx -t
systemctl enable nginx
systemctl restart nginx

sleep 2
echo ""
echo "=========================================="
echo " 健康检查结果："
curl -fsS http://127.0.0.1/api/v1/health && echo ""
echo " 数据库统计："
curl -fsS http://127.0.0.1/api/v1/stats | head -c 320 && echo "..."
PUB_IP="$(curl -fsS --max-time 3 https://api.ipify.org 2>/dev/null || echo '<你的公网IP>')"
echo ""
echo " 部署完成！现在直接在浏览器访问："
echo "   http://${PUB_IP}/"
echo "=========================================="
