# Nextcloud 归档（以 Talk 房间为准）

纪要生成后，选择 **bot 所在的 Talk 群/房间**，系统自动：

1. 归档到 `会议纪要-<群名>/<日期>-<标题>/`（群名本身以“会议纪要”开头时不再重复加前缀）；
2. 把该目录 **只读** 共享给这个群的组；如果群没有组、只有成员，就逐个共享给成员；
3. 把纪要摘要和目录链接 **推回同一个 Talk 群**。

没有 `departments.json`，也不需要手工建部门/目录。**bot 被拉进哪个群，哪个群就是归档目标。**

## 数据流

```
Talk 群（bot 是参与者）
   │  GET /apps/spreed/api/v4/room
   │  GET /apps/spreed/api/v4/room/{token}/participants
   ▼
群名 → 目录名        组/成员 → 只读共享目标
   │
   ├── WebDAV MKCOL/PUT
   ├── OCS 共享（组 permissions=1；无组时按用户共享）
   └── Talk 推送回同一个 room token
```

## 配置

`/home/eli/meeting-asr-service/data/nextcloud.env`（0600，不入库）：

```dotenv
NEXTCLOUD_BASE_URL=https://cloud.savorcare.com
NEXTCLOUD_USER=meeting-bot
NEXTCLOUD_APP_PASSWORD=<app password>
MEETING_API_TOKEN=<可选；设置后 /v1/* 需要 Bearer token>
```

服务账号已经创建为 `meeting-bot`。它只需要是目标 Talk 群的参与者；不需要 Nextcloud 管理员。

修改 env 后重启 `meeting-ui`（配置是进程内单例）。

## 使用

页面「4 · 归档到 Nextcloud」里会列出 bot 当前所在的 Talk 群：

- 群里有 Nextcloud 组：共享给组（只读），群成员通过组获得权限；
- 群里只有用户：逐个共享给这些用户（只读）；
- 一对一、changelog、Note-to-self、以及只有 bot 自己的房间会被过滤掉；
- 同名群目录冲突时自动加 room token 后缀。

第一次归档某个群时，自动创建 `会议纪要-<群名>` 目录和共享；后续复用。

## API

```http
GET  /v1/archive/rooms
     → {"enabled": true, "rooms": [
          {"token":"...", "name":"研发例会", "type":2,
           "groups":["RnD_ALL"], "user_count":8, "folder":"会议纪要-研发例会"}
        ]}

POST /v1/web/archive
{
  "markdown":   "纪要 Markdown（必填）",
  "title":      "会议标题",
  "room":       "Talk room token（必填）",
  "transcript": "逐字稿 Markdown（可选）",
  "meta":       {"job_id": "..."},
  "push_talk":  true
}
     → {ok, room, folder, url, files, shares, talk}
```

`room` 不是 bot 参与的群 → 400；Nextcloud 写失败 → 502；不会返回假成功。
Talk 推送失败不会让归档失败，`talk.ok=false` + `error`。

旧版 `/v1/archive/departments` 和 `department` 字段仅保留兼容，不再由页面使用。

## 认证

设置 `MEETING_API_TOKEN` 后，除 `/health`、`/v1/health`、`/v1/auth-check` 外，
所有 `/v1/*` 需要 `Authorization: Bearer <token>`。页面首次 401 会弹窗要求输入，
并在原请求上重试（不会刷新丢纪要）；右上角「API Token」可改/清除。

当前 token 在 GPU 机：

```bash
cat /home/eli/meeting-asr-service/data/api_token.txt
```

## 测试

```bash
cd /home/eli/ai-tool/meeting-asr-service
python3 scripts/test_nextcloud.py
```

脚本以 `meeting-bot` 身份列出房间，归档到 `9bcrcv4n`（会议纪要测试），并验证：

- 房间目录存在（WebDAV PROPFIND）
- `minutes.md` 可读
- 房间里的组（`admin`）有只读共享
- Talk 消息 id 返回

## 已知限制

- bot 必须是群成员；没被拉进群就不会出现在列表里。
- 群名改名不会自动重命名已存在的归档目录（后续归档仍用旧目录）。
- 群里有组时只共享给组，不再逐个共享给用户（避免重复）。
- 服务账号配额 50 GB；纪要本身很小，以后要传音频再扩容。
- 归档日期固定 UTC+8（`ARCHIVE_TZ_OFFSET_HOURS` 可改）。
- 测试数据 `会议纪要测试`、`测试部门`、`测试部门2` 在 Nextcloud 里，确认后可删。
