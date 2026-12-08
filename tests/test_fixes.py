# -*- coding: utf-8 -*-
import asyncio
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

# 允许在未安装 astrbot 主体的独立环境中直接运行单元测试
_REPO_PARENT = str(Path(__file__).resolve().parents[2])
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)

try:
    import astrbot  # noqa: F401
except ModuleNotFoundError:
    astrbot_mod = types.ModuleType("astrbot")
    api_mod = types.ModuleType("astrbot.api")
    api_mod.logger = MagicMock()

    event_mod = types.ModuleType("astrbot.api.event")

    class _DummyEvent:
        pass

    class _DummyChain(list):
        pass

    class _DummyFilter:
        class EventMessageType:
            GROUP_MESSAGE = "group"

        @staticmethod
        def on_llm_request(*args, **kwargs):
            return lambda fn: fn

        @staticmethod
        def event_message_type(*args, **kwargs):
            return lambda fn: fn

        @staticmethod
        def after_message_sent(*args, **kwargs):
            return lambda fn: fn

        @staticmethod
        def command(*args, **kwargs):
            return lambda fn: fn

    event_mod.AstrMessageEvent = _DummyEvent
    event_mod.MessageChain = _DummyChain
    event_mod.filter = _DummyFilter

    platform_mod = types.ModuleType("astrbot.api.platform")

    class _DummyMessageType:
        GROUP_MESSAGE = "group"

    platform_mod.MessageType = _DummyMessageType

    star_mod = types.ModuleType("astrbot.api.star")

    class _DummyContext:
        pass

    class _DummyStar:
        def __init__(self, context=None):
            self.context = context

    star_mod.Context = _DummyContext
    star_mod.Star = _DummyStar

    core_mod = types.ModuleType("astrbot.core")
    msg_mod = types.ModuleType("astrbot.core.message")
    comp_mod = types.ModuleType("astrbot.core.message.components")

    class _DummyComp:
        def __init__(self, *args, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
            if args and not hasattr(self, "text"):
                self.text = args[0]

    class _Plain(_DummyComp):
        pass

    class _At(_DummyComp):
        pass

    class _AtAll(_At):
        pass

    class _Image(_DummyComp):
        pass

    class _Reply(_DummyComp):
        pass

    comp_mod.At = _At
    comp_mod.AtAll = _AtAll
    comp_mod.Image = _Image
    comp_mod.Plain = _Plain
    comp_mod.Reply = _Reply

    sys.modules.update(
        {
            "astrbot": astrbot_mod,
            "astrbot.api": api_mod,
            "astrbot.api.event": event_mod,
            "astrbot.api.platform": platform_mod,
            "astrbot.api.star": star_mod,
            "astrbot.core": core_mod,
            "astrbot.core.message": msg_mod,
            "astrbot.core.message.components": comp_mod,
        }
    )

from astrbot.core.message.components import Plain  # noqa: E402
from astrbot_plugin_group_watch.image_service import ImageService  # noqa: E402
from astrbot_plugin_group_watch.main import GroupWatchPlugin, evaluate_judge_related  # noqa: E402
from astrbot_plugin_group_watch.state import IgnoreUserStorage, SilenceStorage  # noqa: E402


def _make_group_event(
    *,
    session_id: str,
    group_id: str,
    sender_id: str,
    sender_name: str,
    text: str,
    self_id: str = "999999",
    card: str = "",
    get_info_mock: AsyncMock | None = None,
):
    ev = MagicMock()
    ev.unified_msg_origin = session_id
    ev.get_group_id.return_value = group_id
    ev.get_sender_id.return_value = sender_id
    ev.get_sender_name.return_value = sender_name
    ev.get_self_id.return_value = self_id
    ev.get_extra.return_value = False
    ev.get_messages.return_value = [Plain(text)]
    ev.message_str = text
    ev.message_obj = SimpleNamespace(message=[Plain(text)])
    ev.get_platform_name.return_value = "aiocqhttp"
    if get_info_mock is not None:
        ev.bot = SimpleNamespace(get_group_member_info=get_info_mock)
    elif card:
        ev.bot = SimpleNamespace(
            get_group_member_info=AsyncMock(return_value={"card": card})
        )
    else:
        ev.bot = None
    return ev


class TestGroupWatchFixes(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self._tmpdir.name)
        self.ctx = MagicMock()
        orig_silence = SilenceStorage
        orig_ignore = IgnoreUserStorage
        with (
            patch(
                "astrbot_plugin_group_watch.state.SilenceStorage",
                side_effect=lambda target_path=None: orig_silence(tmp / "silence.json"),
            ),
            patch(
                "astrbot_plugin_group_watch.main.IgnoreUserStorage",
                side_effect=lambda target_path=None: orig_ignore(tmp / "ignore.json"),
            ),
        ):
            self.plugin = GroupWatchPlugin(self.ctx, {"enabled": True})

    def _make_plugin(self, config: dict):
        tmp = Path(self._tmpdir.name)
        orig_silence = SilenceStorage
        orig_ignore = IgnoreUserStorage
        with (
            patch(
                "astrbot_plugin_group_watch.state.SilenceStorage",
                side_effect=lambda target_path=None: orig_silence(tmp / "silence.json"),
            ),
            patch(
                "astrbot_plugin_group_watch.main.IgnoreUserStorage",
                side_effect=lambda target_path=None: orig_ignore(tmp / "ignore.json"),
            ),
        ):
            return GroupWatchPlugin(self.ctx, config)

    def tearDown(self):
        self.plugin.state_mgr.cancel_all_debounce()
        self.plugin.img_service.cancel_all()
        self._tmpdir.cleanup()

    def test_json_trailing_comma_parsing(self):
        r"""测试 JSON 解析对尾逗号的容错清理 (r'\1' 引用捕获组)"""
        raw_dict = '{"target": "bot", "score": 85, }'
        parsed = self.plugin._parse_json(raw_dict)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.get("target"), "bot")
        self.assertEqual(parsed.get("score"), 85)

        raw_arr = '{"target": "everyone", "tags": ["a", "b", ], }'
        parsed_arr = self.plugin._parse_json(raw_arr)
        self.assertIsNotNone(parsed_arr)
        self.assertEqual(parsed_arr.get("tags"), ["a", "b"])

    def test_target_user_veto_and_unavailable_model(self):
        """测试发言对象 target=='user' 一票否决、公开发言达标唤醒以及模型不可用防误触"""
        judge_public = {
            "related": True,
            "target": "everyone",
            "score": 82,
            "threshold": 55,
            "reason": "公开发言，适合回应",
        }
        self.assertTrue(evaluate_judge_related(judge_public))

        judge_public_no_key = {
            "target": "everyone",
            "score": 68,
            "threshold": 55,
            "reason": "公开发言探讨",
        }
        self.assertTrue(evaluate_judge_related(judge_public_no_key))

        judge_user = {
            "related": True,
            "target": "user",
            "score": 95,
            "threshold": 55,
            "reason": "群友私聊讨论",
        }
        self.assertFalse(evaluate_judge_related(judge_user))

        judge_unavailable = {
            "related": False,
            "target": "everyone",
            "score": 0,
            "threshold": 0,
            "reason": "没有可用的判断模型",
        }
        self.assertFalse(evaluate_judge_related(judge_unavailable))

        judge_bot = {
            "related": True,
            "target": "bot",
            "score": 80,
            "threshold": 55,
            "reason": "明确询问机器人",
        }
        self.assertTrue(evaluate_judge_related(judge_bot))

        judge_below_threshold = {
            "related": True,
            "target": "everyone",
            "score": 40,
            "threshold": 55,
            "reason": "分值未达门槛",
        }
        self.assertFalse(evaluate_judge_related(judge_below_threshold))

    def test_image_extraction_from_image_urls(self):
        """测试从 AstrBot 4.29+ 标准的 req.image_urls 中提取图片"""
        class MockReq:
            def __init__(self, urls):
                self.image_urls = urls
                self.prompt = "测试纯文本 prompt"

        req = MockReq(["http://example.com/pic1.png", "C:/temp/pic2.jpg"])
        images = ImageService.extract_prompt_images(req)
        self.assertEqual(len(images), 2)
        self.assertEqual(images[0], "http://example.com/pic1.png")
        self.assertEqual(images[1], "C:/temp/pic2.jpg")

    async def test_describe_images_preserves_temp_files(self):
        """describe_images 结束后不得删除系统临时目录中的图片文件"""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(b"fake-png")
            tmp_path = tmp.name

        try:
            provider = MagicMock()
            provider.multimodal = True
            provider.text_chat = AsyncMock(
                return_value=SimpleNamespace(completion_text="一只橘猫在打盹")
            )
            entry = {}
            await self.plugin.img_service.describe_images(
                provider, "group_1", entry, [tmp_path]
            )
            self.assertEqual(entry.get("image_state"), "ready")
            self.assertEqual(entry.get("image_desc"), "一只橘猫在打盹")
            self.assertNotIn("_image_task", entry)
            self.assertTrue(os.path.exists(tmp_path), "插件不得越权删除临时目录图片")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    async def test_silence_blocks_repeat_egg(self):
        """静默期内连续发送相同消息不会触发排队复读"""
        plugin = self._make_plugin(
            {"enabled": True, "repeat_trigger_count": 3, "judge_enabled": False}
        )
        plugin._send_plain_message = AsyncMock(return_value=True)

        sid = "onebot:GroupMessage:1001"
        plugin.state_mgr.set_silence(sid, time.time() + 300)

        for idx in range(3):
            ev = _make_group_event(
                session_id=sid,
                group_id="1001",
                sender_id=f"u{idx}",
                sender_name=f"群友{idx}",
                text="确实",
            )
            await plugin.on_group_message(ev)

        plugin._send_plain_message.assert_not_awaited()
        decisions = plugin.state_mgr.get_state(sid).get("decisions") or []
        self.assertFalse(any(d.get("mode") == "repeat" for d in decisions))

    async def test_multi_group_independent_bot_name(self):
        """多群场景下每个群独立解析自己的群名片，不复用第一个群缓存的名片"""
        plugin = self._make_plugin({"enabled": True, "judge_enabled": False})

        info_mock = AsyncMock(
            side_effect=[{"card": "群1名片"}, {"card": "群2名片"}]
        )
        sid1 = "onebot:GroupMessage:1001"
        sid2 = "onebot:GroupMessage:1002"

        await plugin.on_group_message(
            _make_group_event(
                session_id=sid1,
                group_id="1001",
                sender_id="u1",
                sender_name="甲",
                text="你好",
                get_info_mock=info_mock,
            )
        )
        await plugin.on_group_message(
            _make_group_event(
                session_id=sid2,
                group_id="1002",
                sender_id="u2",
                sender_name="乙",
                text="大家好",
                get_info_mock=info_mock,
            )
        )
        # 第二个群再次发言不再重复请求平台接口
        await plugin.on_group_message(
            _make_group_event(
                session_id=sid2,
                group_id="1002",
                sender_id="u3",
                sender_name="丙",
                text="在吗",
                get_info_mock=info_mock,
            )
        )

        self.assertEqual(info_mock.await_count, 2)
        s1 = plugin.state_mgr.get_state(sid1)
        s2 = plugin.state_mgr.get_state(sid2)
        self.assertEqual(s1["bot_name"], "群1名片")
        self.assertTrue(s1["bot_name_resolved"])
        self.assertEqual(s2["bot_name"], "群2名片")
        self.assertTrue(s2["bot_name_resolved"])

        plugin.record_bot_message(sid2, "在的")
        rendered = plugin.state_mgr.render_context(sid2, 5, plugin._bot_id, s2["bot_name"])
        self.assertIn("群2名片", rendered)
        self.assertNotIn("群1名片", rendered)

    async def test_debounce_max_wait_cap(self):
        """防抖窗口超过配置的 max_wait 上限时应截断剩余等待时长（默认 30s 及自定义上限）"""
        plugin = self._make_plugin({"enabled": True, "debounce_seconds": 5})
        sid = "onebot:GroupMessage:2001"
        state = plugin.state_mgr.get_state(sid)
        state["_batch_first_ts"] = time.time() - 28.0

        captured: list[float] = []

        async def fake_job(session_id: str, kind: str, wait_sec: float):
            captured.append(wait_sec)

        plugin._debounced_job = fake_job  # type: ignore[method-assign]
        plugin._schedule(sid, "judge", entry={"text": "test"})
        await asyncio.sleep(0)

        self.assertEqual(len(captured), 1)
        self.assertGreaterEqual(captured[0], 0.0)
        self.assertLessEqual(captured[0], 2.1)

        state["_batch_first_ts"] = time.time() - 35.0
        plugin._schedule(sid, "judge", entry={"text": "test2"})
        await asyncio.sleep(0)
        self.assertEqual(captured[-1], 0.0)

        # 自定义上限 debounce_max_wait_seconds=10
        plugin_custom = self._make_plugin(
            {"enabled": True, "debounce_seconds": 5, "debounce_max_wait_seconds": 10}
        )
        sid_custom = "onebot:GroupMessage:2001b"
        state_custom = plugin_custom.state_mgr.get_state(sid_custom)
        state_custom["_batch_first_ts"] = time.time() - 8.5
        captured_custom: list[float] = []

        async def fake_job_custom(session_id: str, kind: str, wait_sec: float):
            captured_custom.append(wait_sec)

        plugin_custom._debounced_job = fake_job_custom  # type: ignore[method-assign]
        plugin_custom._schedule(sid_custom, "judge", entry={"text": "custom"})
        await asyncio.sleep(0)
        self.assertGreaterEqual(captured_custom[0], 0.0)
        self.assertLessEqual(captured_custom[0], 1.6)
        self.assertEqual(plugin_custom._status_payload()["debounce_max_wait_seconds"], 10)

    async def test_debounced_job_pops_task_before_evaluate_without_interrupting(self):
        """倒计时结束后先从 debounce_tasks 摘除，新消息不会取消在飞评估请求且不丢失新消息唤醒句柄"""
        sid = "onebot:GroupMessage:2002"
        state = self.plugin.state_mgr.get_state(sid)
        ev1 = _make_group_event(
            session_id=sid, group_id="2002", sender_id="u1", sender_name="甲", text="第一句"
        )
        ev2 = _make_group_event(
            session_id=sid, group_id="2002", sender_id="u2", sender_name="乙", text="第二句"
        )
        self.plugin.state_mgr.append(
            sid, {"ts": time.time(), "uid": "u1", "name": "甲", "text": "第一句", "is_bot": False}
        )
        state["last_human_event"] = ev1

        started = asyncio.Event()
        release = asyncio.Event()
        calls: list[list[str]] = []

        async def fake_judge(session_id: str, sender_id: str = "", batch_entries=None):
            texts = [str(e.get("text") or "") for e in (batch_entries or [])]
            calls.append(texts)
            if len(calls) == 1:
                started.set()
                await release.wait()
                return {
                    "related": False,
                    "target": "everyone",
                    "score": 10,
                    "raw_score": 10,
                    "threshold": 55,
                    "reason": "skip",
                }
            return {
                "related": True,
                "target": "everyone",
                "score": 80,
                "raw_score": 80,
                "threshold": 55,
                "reason": "reply",
            }

        self.plugin._judge_related = fake_judge  # type: ignore[method-assign]
        self.plugin._wake_main_pipeline = AsyncMock(return_value=True)

        self.plugin._schedule(
            sid, "judge", delay=0.01, entry={"ts": time.time(), "uid": "u1", "name": "甲", "text": "第一句"}
        )
        task1 = self.plugin.state_mgr.debounce_tasks[sid]
        await asyncio.wait_for(started.wait(), timeout=1.0)

        # 进入 _evaluate 时已从 debounce_tasks 摘除
        self.assertNotIn(sid, self.plugin.state_mgr.debounce_tasks)

        # 在飞期间到达新消息，更新 last_human_event 并创建新任务但不打断 task1
        entry2 = {"ts": time.time(), "uid": "u2", "name": "乙", "text": "第二句"}
        state["last_human_event"] = ev2
        self.plugin.state_mgr.append(sid, {**entry2, "is_bot": False})
        self.plugin._schedule(sid, "judge", delay=0.02, entry=entry2)
        task2 = self.plugin.state_mgr.debounce_tasks[sid]

        self.assertFalse(task1.cancelled())
        release.set()
        await asyncio.wait_for(task1, timeout=1.0)
        await asyncio.wait_for(task2, timeout=1.0)
        # 若 task2 撞锁，尾部补跑可能再创建一次任务，等待其收尾
        tail_task = self.plugin.state_mgr.debounce_tasks.get(sid)
        if tail_task:
            await asyncio.wait_for(tail_task, timeout=1.0)

        self.assertFalse(task1.cancelled())
        self.assertEqual(calls, [["第一句"], ["第二句"]])
        self.plugin._wake_main_pipeline.assert_awaited_once_with(ev2)

    async def test_batch_truncates_to_latest_n_and_matches_front_wake_word(self):
        """单批超过 judge_context_count 时仅取最新 N 条，且能命中批次前部消息的唤醒词"""
        plugin = self._make_plugin(
            {
                "enabled": True,
                "judge_context_count": 3,
                "wake_words": ["小助手"],
                "reply_willingness": 3,
            }
        )
        plugin._wake_main_pipeline = AsyncMock(return_value=False)

        captured_prompts: list[str] = []

        async def fake_text_chat(**kwargs):
            captured_prompts.append(kwargs.get("prompt", ""))
            return SimpleNamespace(
                completion_text='{"target": "bot", "score": 60, "reason": "提到了小助手"}'
            )

        provider = MagicMock()
        provider.text_chat = AsyncMock(side_effect=fake_text_chat)
        plugin._judge_provider = MagicMock(return_value=provider)

        sid = "onebot:GroupMessage:2003"
        state = plugin.state_mgr.get_state(sid)
        entries = [
            {"ts": time.time(), "uid": "u0", "name": "零", "text": "旧消息0 小助手", "is_bot": False},
            {"ts": time.time(), "uid": "u1", "name": "一", "text": "旧消息1", "is_bot": False},
            {"ts": time.time(), "uid": "u2", "name": "二", "text": "新消息2 小助手", "is_bot": False},
            {"ts": time.time(), "uid": "u3", "name": "三", "text": "新消息3", "is_bot": False},
            {"ts": time.time(), "uid": "u4", "name": "四", "text": "新消息4", "is_bot": False},
        ]
        for e in entries:
            plugin.state_mgr.append(sid, e)
        state["_pending_entries"] = list(entries)
        state["last_human_event"] = None

        await plugin._evaluate(sid, "judge")

        self.assertEqual(len(captured_prompts), 1)
        prompt = captured_prompts[0]
        target_section = prompt.split("【本次待评估的本批新消息", 1)[1]
        self.assertNotIn("旧消息0", target_section)
        self.assertNotIn("旧消息1", target_section)
        self.assertIn("新消息2 小助手", target_section)
        self.assertIn("新消息3", target_section)
        self.assertIn("新消息4", target_section)
        self.assertIn("关注词/别名提醒", prompt)

        decisions = state["decisions"]
        final_decision = decisions[-1]
        self.assertEqual(final_decision["score"], 85)
        self.assertTrue(final_decision["related"])
        self.assertTrue(final_decision["target_text"].startswith("[打包3条] "))


if __name__ == "__main__":
    unittest.main()
