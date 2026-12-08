# Nextcloud 归档

纪要生成后，一键归档到 Nextcloud，并按部门做**只读**共享；同时推送一条 Talk 消息。

## 数据流

```
minutes.md / transcript.md / meta.json
        │
        ▼
meeting-bot（Nextcloud 服务账号）
  /会议纪要-<部门>/<YYYY-MM-DD>-<标题>/
        │
        ├── WebDAV MKCOL + PUT
        ├── OCS 共享：/会议纪要-<部门> → <部门组>，permissions=1（只读）
        └── Talk：POST /apps/spreed/api/v1/chat/<room-token>
```

部门成员在 Nextcloud 根目录看到 `会议纪要-<部门>`（共享挂载点），只能读，不能改。
服务账号 `meeting-bot` 拥有目录，应用用它写入。

## 配置

### 1. 服务账号

已经创建 `meeting-bot`，凭据在 GPU 机的：

```
/home/eli/meeting-asr-service/data/nextcloud.env
```

格式：

```dotenv
NEXTCLOUD_BASE_URL=https://cloud.savorcare.com
NEXTCLOUD_USER=meeting-bot
NEXTCLOUD_APP_PASSWORD=<app password>
NEXTCLOUD_DEPARTMENTS_FILE=/data/departments.json
NEXTCLOUD_TALK_ROOM=<默认 Talk 房间 token>
MEETING_API_TOKEN=<可选；设置后 /v1/* 需要 Bearer token>
```

该文件不应提交到 git（`data/` 已忽略），权限 0600。

### 2. 部门映射

`/data/departments.json`，容器内路径；宿主路径：

```
/home/eli/meeting-asr-service/data/departments.json
```

```json
{
  "研发": {"group": "RnD_ALL", "folder": "会议纪要-研发", "talk_room": ""},
  "临床": {"group": "Clinical_Application", "folder": "会议纪要-临床"}
}
```

- `group`：必填，Nextcloud 组名；共享给这个组，权限固定为只读。
- `folder`：可选，默认 `会议纪要-<部门>`；不要带 `/`。
- `talk_room`：可选，默认用 `NEXTCLOUD_TALK_ROOM`；为空则只归档、不推送。

部门目录和共享在**第一次归档时自动创建**，不需要手工建。
修改 `departments.json` 或 `nextcloud.env` 后要重启 `meeting-ui`（配置是进程内单例）。

### 3. Talk 房间

服务账号必须是该房间的参与者。当前测试房间：

```
会议纪要测试    token = 9bcrcv4n
```

生产建议每个部门建一个房间，把 `meeting-bot` 拉进去，然后在 `departments.json` 里填各自的 `talk_room`。
当前配置没有逐部门房间，全部回落到 `NEXTCLOUD_TALK_ROOM=9bcrcv4n`，这是测试用房。

## API

```http
GET  /v1/archive/departments
     → {"enabled": true, "departments": [{name, group, folder, talk_configured}]}

POST /v1/web/archive
{
  "markdown":   "纪要 Markdown（必填）",
  "title":      "会议标题",
  "department": "研发",
  "transcript": "逐字稿 Markdown（可选）",
  "meta":       {"job_id": "..."},
  "push_talk":  true
}
     → {ok, department, folder, url, files, share, talk}
```

`markdown` 为空、部门不存在、Nextcloud 不可达都会返回错误，不会返回假成功。
Talk 推送失败不会让归档失败，结果里 `talk.ok=false` + `error`。

## 认证

设置 `MEETING_API_TOKEN` 后，除 `/health`、`/v1/health`、`/v1/auth-check` 外，
所有 `/v1/*` 需要：

```
Authorization: Bearer <token>
```

页面首次遇到 401 会弹窗要求输入；token 存在浏览器 `localStorage`，右上角
「API Token」可以修改或清除。

当前 token 在 GPU 机：

```
/home/eli/meeting-asr-service/data/api_token.txt
```

## 测试

```bash
cd /home/eli/ai-tool/meeting-asr-service
python3 scripts/test_nextcloud.py
```

该脚本用 `meeting-bot` 归档到 `测试部门`，并独立验证：

- 部门目录存在（WebDAV PROPFIND）
- `minutes.md` 可读
- `admin` 组只读共享存在
- Talk 消息 id 返回

## 已知限制

- 只做**部门级只读共享**，不细分到个人；个人权限由 Nextcloud 组管理。
- 未使用 Group Folders；走服务账号目录 + 普通组共享。现有 `研发`/`OpenProject`
  两个 Group Folder 不受影响。
- 服务账号配额 50 GB；纪要本身很小，但如果以后上传音频要扩容。
- 归档日期固定 UTC+8（`ARCHIVE_TZ_OFFSET_HOURS` 可改）；容器本身是 UTC。
- 归档是同步请求；90 分钟会议的 minutes + transcript 约几十 KB，实测 ~8 秒。
