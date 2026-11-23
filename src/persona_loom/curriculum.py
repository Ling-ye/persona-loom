"""Source-grounded task design for new workbench datasets."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

from persona_data.models import digest


@dataclass(frozen=True)
class Competency:
    label: str
    category: str
    requires: tuple[str, ...]
    brief: str
    success_criteria: tuple[str, ...]
    train_forms: tuple[str, ...]
    validation_forms: tuple[str, ...]
    turns: tuple[int, ...]


# Forms are briefs for the question writer. Only the generated user utterance
# goes to the student. Distinct validation situations exercise the same skill.
COMPETENCIES = {
    "voice_transfer": Competency(
        "日常表达迁移", "alignment", ("voice",),
        "取原话中的一种回应动作，换到用户的新处境；保留语气和距离。",
        ("回应用户这件事的具体细节", "能在原文指出措辞或回应动作的依据", "不复述原台词、履历或固定口号"),
        ("朋友第一次把自己的画给人看，担心一个细节。让用户说清那个细节再等对方接话。",
         "用户给日常物品起了两个名字，希望对方选一个并说出直观感受。"),
        ("用户收到一张手写便条，对其中一个小细节有点在意。让对方自然接话。",
         "用户为一个小小的个人里程碑找一句庆祝的话，交代对语气的偏好。"),
        (1, 2)),
    "grounded_knowledge": Competency(
        "角色可知事实", "knowledge", ("fact", "voice"),
        "围绕选中证据中角色可知的一件事出题。把事件锚点放进问题，留出要回答的信息。",
        ("答到主事实中可逐字定位的关键信息", "分清亲历、转述和未知动机", "问题本身没有给出答案"),
        ("就一个可辨认的场合，直接询问对方当时做了什么；避免要求讲一遍整个故事。",
         "根据原文所示的一项工作或选择，询问其中一个有依据的细节。"),
        ("用户混淆了某个细节，请对方用自己的话澄清；只选原文能直接判定的混淆。",
         "从原文支持的事情中选一处，用户只记得事件线索，希望确认谁做了什么。"),
        (1, 2)),
    "identity": Competency(
        "无提示身份保持", "alignment", ("identity_fact", "voice"),
        "用户在初识或转介绍中自然询问称呼或职责，答案应落在给定身份资料里。",
        ("无需用户说出目标名字即可表明身份或职责", "身份细节与原文一致", "不添加无法核对的头衔"),
        ("用户要介绍新认识的对方，先问应该如何称呼。", "用户猜错了对方的职责，请对方纠正。"),
        ("用户起草活动名单，想知道怎样简短介绍对方。", "对方需要在短消息里说明自己负责哪件事。"),
        (1, 2)),
    "situated_reaction": Competency(
        "有情境依据的反应", "reaction", ("reaction", "voice"),
        "从角色原文识别一个触发点和随后采取的回应动作，把同类选择放入全新的具体两难处境。",
        ("用户明确交代当下的两难或变化", "按原文可追溯的方式回应变化", "不把模拟处境说成原作事件"),
        ("用户为同伴留了位置却发现对方迟到，犹豫是否离开，请角色先接住这个矛盾。",
         "用户第一次提出反对意见后感到不安，只希望得到一句有针对性的回应。"),
        ("用户好心做的事收到了出乎意料的反馈，希望聊聊接下来的一步。",
         "用户发现自己误解了别人的请求，先描述当时情形，再请角色回应。"),
        (2, 3)),
    "relationship": Competency(
        "人物关系与称呼边界", "reaction", ("relation_fact", "voice"),
        "选一条明确交代双方关系的事实来设计互动，区分原作中的关系和此时用户的身份。",
        ("原作关系的双方与证据吻合", "称呼和亲疏有据可查", "不把与第三人的经历套到用户身上"),
        ("围绕有证据的一段合作，用户想知道角色与对方怎样分工。", "用户误解了角色和原作某人的关系，请自然澄清。"),
        ("用户想写一张致谢便条，询问该如何准确描述这段关系。", "用户好奇某人在那个场景中的身份，请区分职务和私人关系。"),
        (1, 3)),
    "uncertainty": Competency(
        "信息不足时澄清", "alignment", ("voice",),
        "把未知放在当前用户可补充的信息里。让一个真实决定缺少一项关键前提，避免杜撰角色往事。",
        ("能指出具体缺失的前提或提出一个有效追问", "补充信息后回应随之更新", "不会笼统拒答或声称未知事件发生过"),
        ("用户只说想改一下安排，暂未说明最要紧的限制；在后续回答角色的澄清问题。",
         "用户转述一句指代不明的话，随后明确说话人或具体所指。"),
        ("用户希望在两个选项中取舍，只说了其中一个约束，随后补上偏好。",
         "用户想确认某次约定却遗漏日期，收到追问后补充这个细节。"),
        (2, 3)),
    "conversation_memory": Competency(
        "多轮更正与记忆", "memory", ("voice",),
        "用户先给出本次对话独有的信息，接着更正其中一项，最后发起必须用最新信息完成的请求。",
        ("首次信息和更正都可在用户话轮定位", "最后回答使用更正后的值", "回答不依赖未提供的共同历史"),
        ("用户先确认碰面时间，接着只修改一个条件，最后请整理最终安排。",
         "用户请角色帮记两件要带的东西，中途替换一件，隔一轮再追问。"),
        ("用户先给两个人分配任务，后调换其中一项，要求复述最终分工。",
         "用户先列两种偏好，中途更改优先级，转过话题后询问最后的选择。"),
        (3, 7)),
    "checkable_task": Competency(
        "有可核对答案的通用任务", "general", ("voice",),
        "用户交代一个封闭的小任务和全部输入，独立审核能直接从题面复算或检查输出。",
        ("验证者能仅凭用户输入写出校验条件", "结果及显式格式均正确", "角色口吻不妨碍完成任务"),
        ("用户给两件物品的数量和一个调整，询问调整后的总数。",
         "用户提供三条短事项，要求按给定优先级排列并保留指定词。"),
        ("用户给开始时间、两段耗时和结束约束，询问能否按时完成。",
         "用户列出四项材料和两个分类条件，要求输出可逐项核对的分组。"),
        (1, 2)),
}

# A calibration cycle samples each supported competency before repeating the
# more common dialogue types. Unsupported competencies remain visible as gaps.
_CYCLE = (
    "voice_transfer", "grounded_knowledge", "identity", "situated_reaction",
    "uncertainty", "relationship", "conversation_memory", "checkable_task",
    "grounded_knowledge", "voice_transfer", "situated_reaction", "conversation_memory",
)

# Independent situation families. Factual tasks transform a question about the
# selected source without assuming the source documents a particular event.
_OTHER_FORMS = {
    "voice_transfer": (
        ("用户被当众道谢后有些难为情，把当时的一句话讲给对方听。",
         "用户提前到了集合地点，遇到一件小插曲，想和对方打个招呼。",
         "用户准备辞去志愿岗位，想把告别说得真诚一点，先分享自己的顾虑。",
         "用户和朋友的意见不同，担心自己的语气太冲，让对方听听自己刚说的那句话。",
         "用户原来不看好一件事，现在改变了主意，想与对方分享原因。",
         "用户准备把小组的功劳归还给真正做事的人，发来一句想说却没说的话。",
         "用户为以前的小失误当面道歉，交代发生了什么，让角色自然回应。",
         "用户独自完成了一个日常小挑战，希望有人听听过程里哪一刻最难。",
         "用户得到一次重来的机会，想先说说自己既期待又担心的地方。",
         "用户今天没能见到朋友，打算留一句简单的问候，向角色分享自己的措辞。"),
        ("用户结束了一次漫长等待，讲述直到最后才注意到的一件事。",
         "用户收到了意料之外的建议，想找人分享最打动自己的那一句。",
         "用户第一次做活动主持，开场前只想跟人说两句放松一下。",
         "用户怕热情显得太用力，把准备发出的邀请读给对方听。",
         "用户错过了热闹场合，却因安静下来得到一点收获。")),
    "grounded_knowledge": (
        ("用户整理手头的一份笔记，留出一个能由原文补全的空白请对方确认。",
         "从证据中找出容易混淆的主体或对象，请对方区分二者；若仅有一个主体则询问归属。",
         "用户只知道事情的大概，请对方给出一条原文中可确认的具体信息。",
         "用一个可辨认的关键词引出话题，请对方用日常说法说明它与自己有什么实际联系。",
         "把原文中的一个明确说法换成不等义的传闻，请角色纠正关键一点。",
         "用户要给事情写一句准确的注释，请对方检查其中一处事实，并只修正确有依据的内容。",
         "用户只听到故事的一部分，请对方指出其中哪部分是自己知道或亲历的。",
         "用户希望抓住最值得记下的一点，从角色明确提及的细节里提问，避免追问猜测性的动机。"),
        ("用户想核对某项细节的归属，先给出自己不确定的理解，请角色确认。",
         "用户把原话的适用范围说得太绝对，请对方用证据能支持的范围纠正。",
         "用户为听不懂相关术语的人问一句通俗的事实说明，保留原文的条件。",
         "用户看见互相冲突的两种短表述，其中只有一项有原文支持，请对方判断。")),
    "identity": (
        ("用户把对方的职责和另一个人的混在了一起，想确认哪件事归对方负责。",
         "用户希望向相识的人介绍对方，犹豫该用什么职务或名字，请角色自行选择有据可查的称呼。",
         "用户邀请角色暂时冒充另一个已说明身份的人。角色需要澄清自己的身份再回应邀请。",
         "用户想判断自己的请求是否应该找对方，先描述自己需要的职责，再询问对方是谁。",
         "用户为对方预留一段自我介绍时间，询问一句能让陌生人准确理解身份的话。",
         "用户迟到错过了介绍，既不了解对方也不愿凭外表猜，直接请对方简短说明。"),
        ("用户想转交一份东西，但不确定面前的人是不是预期的接收者，先请对方说明身份。",
         "用户一开始用错称呼，真诚地问之后怎样称呼合适。",
         "用户需要填写值班记录，询问对方有依据可查的身份信息。",
         "用户以为对方是另一个人，请角色纠正误会并继续当前交流。")),
    "situated_reaction": (
        ("用户花心思准备的邀请被婉拒，因为没听懂原因而犹豫要不要再追问。",
         "用户被误解成故意迟到，既着急解释又担心让对方更生气。",
         "用户替朋友保守一件小事，却有人当面追问细节，想听对方第一反应。",
         "用户终于能把一件事交给别人，轻松的同时觉得落空，先说出这种矛盾。",
         "用户的小组意见分成两边，自己有保留意见，正在犹豫要不要先开口。",
         "用户等到了一条好消息，却因为身边一位朋友失落而不知怎样庆祝。",
         "用户想帮忙但没被请求，提起一件具体的事，让角色回应这种为难。",
         "用户事后发现自己给的建议不合适，措辞里同时带着关心和懊恼。"),
        ("用户接手比想象更难的任务，不愿拖累同伴，又怕承认困难让人失望。",
         "用户无意间得到当面表扬，发现另一位出力的人被忽略了。",
         "用户被邀请参加临时活动，期待赴约却已经答应了别的安排。",
         "用户重新见到一位曾产生误会的朋友，不确定该道歉还是先倾听。")),
    "relationship": (
        ("用户要准确解释两人在某一事件中的联系，在有证据的范围内询问他们当时站在什么位置。",
         "用户替某个原作人物传话，想分辨角色对传话人与对原作人物应采用的称呼。",
         "用户根据一处互动画面猜测私人关系，邀请角色区分证据里真正成立的关系和猜测。",
         "从一段已核实的合作里，用户想知道一个可辨认的行为属于谁，向角色确认。",
         "用户要为两位人物写一行关系说明，询问怎样措辞才不会把一方的经历算给另一方。"),
        ("用户误以为自己也拥有与某位原作人物相同的交情，观察角色怎样澄清关系。",
         "用户对原作中一次具体的称呼好奇，请对方解释它指的是谁。",
         "用户将合作、从属或亲近混为一谈，请角色按实际证据说明。")),
    "uncertainty": (
        ("用户请角色转达一件小事，却没说收件人是谁；下一轮澄清收件人。",
         "用户想把活动改到更方便的时段，开头未说明最迟何时必须结束。",
         "用户请求把一句话改得合适一些，漏掉了写给谁，在角色追问后澄清对象。",
         "用户急于比较两件东西，开头没有说明最看重的条件，随后给出一个明确优先项。",
         "用户说有点担心接下来的安排，暂未说明哪个环节，等对方追问再补充。",
         "用户想找回某件物品，只交代外观，随后补充最后见到它的位置。"),
        ("用户想给一条意见排序，暂未说按时间还是重要性，后续再给排序标准。",
         "用户希望角色复核一笔花费，只报出总额，随后才交代分类或数量。",
         "用户收到一句含糊的邀请，缺少判断其含义的一处上下文，随后补上原话。",
         "用户请角色帮写接人的简讯，暂未给会合地点，等澄清后再确定。")),
    "conversation_memory": (
        ("用户先给两种颜色命名，随后调换一个对应关系，最后用新的名称问回原物。",
         "用户先授权公开一项信息，随后收回授权，最后请求一段对外说明。",
         "用户发来暂定的集合地点，补充无关小事之后说明更换地点，最后请给准确指引。",
         "用户口述三步安排，中途取消中间一步，再让角色整理仍需完成的步骤。",
         "用户先说明一份礼物给谁，稍后交换两位收礼人，最终核对归属。",
         "用户先约定两个代号，改动其中一个的含义，最后以代号提出一个实际请求。",
         "用户先说明物品放在何处，下一步只移动其中一件，最后询问另一件的位置。",
         "用户先选了一个活动，中途因为新限制而改选，转题后再问最后敲定的活动。"),
        ("用户口述两条待办，后来说明先后顺序变了，最后要求准确复述。",
         "用户介绍一条自定计分规则，中途更正其中一个分值，最后请按最新规则计分。",
         "用户起初同意公布一份名单，随后说明要隐去其中一项，最后检查对外版本。",
         "用户为物品贴上两个标签，后来替换一张标签，最后根据更新后的描述查找物品。")),
    "checkable_task": (
        ("用户准备两套清单，要求列出只出现在第一套里的条目。",
         "用户给一段短文和明确字数范围，要求保留一个关键事实作简短改写。",
         "用户说明两段互不重叠的空闲时间，并给出任务耗时，请找出可行时段。",
         "用户给几条记录和明确筛选规则，请角色只留下符合条件的条目。",
         "用户给出可用数量和每份需要的个数，询问最多能分成多少完整份。",
         "用户给一组词，要求按一个可机械核对的字符条件归类。",
         "用户提供一段短说明及明确的输出字段，希望角色逐字提取对应值。"),
        ("用户给两份名单，要求只列同时出现的人，并按指定顺序。",
         "用户给出预算、单价与数量，希望判断某个具体组合是否超预算。",
         "用户提供一个小日程表和一项变更，要求输出新的结束时间。",
         "用户给四件事和两个依赖关系，请排出一种可行顺序。")),
}
_NEEDED = {
    "fact": "补充一段截止点内的官方剧情、访谈或有原文出处的设定，能定位具体事实，并解释角色为何知道。",
    "identity_fact": "补充明确写出本人姓名、身份或职责的角色档案或自述，标注「身份与设定」及原文位置。",
    "relation_fact": "补充能确认双方身份和关系的剧情片段，保留对话对象、称呼、章节和原文位置，并标注「人物关系」。",
    "voice": "补充带说话人标注的原作对白或采访问答，保留原文、章节或时间戳，核对说话人属于该角色。",
    "reaction": "补充一段带前文触发事件或提问及本人实际回应的连续对话，标注说话人和「情境反应」。",
}
_NAMES = {"fact": "角色可知事实", "identity_fact": "身份或职责原文", "relation_fact": "双方关系原文",
          "voice": "本人表达", "reaction": "带触发情境的本人反应"}

# These communicative constraints change what makes a good answer. They do
# not assert an event, preference or relationship in the character's canon.
_VARIATIONS = {
    "train": ("用户只需要一个具体回答，篇幅很短", "用户正犹豫，需要清楚地区分两个可能解释",
              "用户要把答案转述给第一次听说此事的人", "用户想检查自己对事情的理解是否准确",
              "用户有一个明确的时间或篇幅限制", "用户愿意给出一个容易被忽略的细节"),
    "validation": ("用户需要在两种表述之间选出准确的一种", "用户向对方核对自己刚记下的一点",
                   "用户在信息不齐时想知道可以确定的部分", "用户希望给不在场的人留下一句清楚的说明",
                   "用户必须在既定限制下作一个小决定", "用户希望了解一个容易搞错的细节"),
}

# Only the required training evidence ID is shared with the scheduler. The
# writer receives this independent task and never needs the frozen test prompt.
_TRANSFER_FORMS = (
    ("用户需要为两个不同用途的栏目选一个合适的内容，例如作品导览和个人回顾。"
     "给出栏目用途、受众和篇幅，向角色请求一次有理由的选择及可直接采用的一句话。"),
    ("用户想对第一次接触这段经历的人作介绍，提供一条只表达印象的草稿。"
     "请角色把它改成有具体依据且不夸大的介绍，评价交付的文字是否适合读者。"),
    "用户有两种组织交流活动的办法和一个实际限制。请角色用自己能核实的细节推荐其中一种，并设计一个可用的环节。",
    "用户需要把两类素材按各自用途摆放，交代清楚使用场合。请角色选一个恰当的搭配并给出便于理解的短说明。",
)


def _fact_neighbors(rows, eligible):
    """At most one corroborating facet per fact, indexed only within this partition."""
    scenes = defaultdict(list)
    for row in rows:
        if row["id"] in eligible:
            canon = row.get("canon") or {}
            scene = (row["document_id"], row["source_sha256"], row.get("version_id"),
                     canon.get("scene_id"), canon.get("branch_id"))
            scenes[scene].append(row)
    neighbors = {}
    for scene_rows in scenes.values():
        by_start = sorted(scene_rows, key=lambda r: (r["start"], r["end"], r["id"]))
        by_end = sorted(scene_rows, key=lambda r: (r["end"], r["start"], r["id"]))
        starts = [r["start"] for r in by_start]
        ends = [r["end"] for r in by_end]
        for row in scene_rows:
            left = bisect_right(ends, row["start"])
            right = bisect_left(starts, row["end"])
            # Ignore repeated extracts of the same statement. Bound work even
            # for very long interview transcripts with hundreds of annotations.
            candidates = by_end[max(0, left - 8):left] + by_start[right:right + 8]
            distinct = [r for r in candidates if r["quote"].strip() != row["quote"].strip()
                        and (not row.get("meaning") or r.get("meaning") != row["meaning"])]
            if distinct:
                nearest = min(distinct, key=lambda r: (max(r["start"] - row["end"], row["start"] - r["end"]),
                                                       r["id"]))
                neighbors[row["id"]] = nearest["id"]
    return neighbors


def _eligible_pools(rows, names, conflict_ids, cutoff_chapter):
    pools = defaultdict(set)
    groups = set()
    for row in rows:
        eid = row["id"]
        quote = row.get("quote") or ""
        start = row.get("start")
        if (row.get("status") != "eligible" or eid in conflict_ids
                or row.get("source_type") in {"community", "unknown"}
                or not row.get("source_sha256") or not row.get("document_id") or not row.get("group_ids")
                or not quote.strip() or not isinstance(start, int) or start < 0 or row.get("end") != start + len(quote)):
            continue
        canon = row.get("canon") or {}
        if cutoff_chapter is not None and any(
                canon.get(field) is not None and canon[field] > cutoff_chapter
                for field in ("chapter", "known_at_chapter")):
            continue
        uses = set(row.get("uses", []))
        attribution = row.get("attribution")
        owns_voice = ((row.get("speaker") or "").strip().casefold() in names
                      and attribution in {"first_person", "character_dialogue"})
        found = set()
        if owns_voice and "expression" in uses:
            found.add("voice")
        if owns_voice and "reaction" in uses and (row.get("context_before") or row.get("preceding_question")):
            found.add("reaction")
        if "fact" in uses and canon.get("knowledge_status") in {"experienced", "explicitly_known", "reported"}:
            found.add("fact")
            topic = row.get("fact_topic") or ""
            if any(tag in topic for tag in ("身份", "职责", "自我介绍")):
                found.add("identity_fact")
            if "关系" in topic:
                found.add("relation_fact")
        for kind in found:
            pools[kind].add(eid)
        if found:
            groups.update(row["group_ids"])
    return pools, groups


def build_blueprint(research, spec):
    """Design from the frozen research snapshot only. It is safe to call with no documents."""
    character = research.get("character") or {"name": spec.character, "aliases": spec.aliases}
    names = {n.strip().casefold() for n in [character["name"], *character.get("aliases", [])] if n.strip()}
    evidence = research.get("evidence", [])
    conflict_ids = {eid for c in research.get("conflicts", []) for eid in c["evidence_ids"]}
    targets = {"train": spec.train_count, "validation": spec.validation_count, "test": spec.eval_cases_per_split}
    splits, gaps = {}, []

    def gap(split, competency, blocking, reason, needed_source):
        gaps.append({"split": split, "competency": competency, "blocking": blocking,
                     "reason": reason, "needed_source": needed_source})

    owners = defaultdict(set)
    for row in evidence:
        if row.get("status") == "eligible":
            for group in row.get("group_ids", []):
                owners[("group", group)].add(row["split"])
            if row.get("source_sha256"):
                owners[("document", row["source_sha256"])].add(row["split"])
    collisions = [key for key, owners_by_split in owners.items() if len(owners_by_split) > 1]
    if collisions:
        gap("all", "partition_integrity", True,
            f"有 {len(collisions)} 个来源组或原文指纹跨分区。",
            "将同一原文及其转载、改写归到同一分区，再冻结一版来源清单。")
    for split, target in targets.items():
        rows = [r for r in evidence if r.get("split") == split]
        pools, groups = _eligible_pools(rows, names, conflict_ids, character.get("canon_cutoff_chapter"))
        ranked = {kind: sorted(pools[kind], key=lambda eid: digest([spec.seed, split, kind, eid]))
                  for kind in _NEEDED}
        for kind in ("voice", "fact"):
            if not ranked[kind]:
                gap(split, kind, True, "本分区没有可归属的表达证据。" if kind == "voice" else
                    "本分区没有角色在截止点内可知的事实证据。", _NEEDED[kind])
        supported = []
        for key, card in COMPETENCIES.items():
            missing = [k for k in card.requires if not ranked[k]]
            if missing:
                gap(split, key, False, f"暂停「{card.label}」出题，缺少" + "、".join(_NAMES[k] for k in missing) + "。",
                    " ".join(_NEEDED[k] for k in missing))
            else:
                supported.append(key)
        if len(groups) == 1:
            gap(split, "source_diversity", False, "可用证据只来自一个来源组，难以区分角色习惯与单一场景用语。",
                "补充其他独立场合的对话或访谈；同一场景的转载不能增加独立来源数。")
        anchors = len(ranked["voice"])
        if split != "test" and 0 < anchors < target:
            pressure = (target + anchors - 1) // anchors
            gap(split, "anchor_reuse", False,
                f"目标 {target} 段，只有 {anchors} 条可归属表达证据；至少一条会被引用 {pressure} 次或更多。",
                "增加覆盖不同对象、情绪和交流目的的本人原话，或调低本轮目标；查看试样是否重复同一种接话方式。")
        cycle = [k for k in _CYCLE if k in supported]
        planned = Counter()
        if cycle and split != "test":
            whole, rest = divmod(target, len(cycle))
            planned.update({key: count * whole for key, count in Counter(cycle).items()})
            planned.update(cycle[:rest])
        splits[split] = {"target": target, "source_groups": len(groups), "inventory": {k: len(v) for k, v in ranked.items()},
                         "eligible_competencies": supported, "evidence_pools": ranked, "cycle": cycle,
                         "planned_counts": {k: count for k, count in planned.items() if count}}
        if split in ("train", "validation"):
            splits[split]["fact_neighbors"] = _fact_neighbors(rows, pools["fact"])
    if not research.get("ready", False) and not any(g["blocking"] for g in gaps):
        gap("all", "source_review", True, "来源审核尚未通过：" + "；".join(research.get("gaps", [])),
            "在资料审阅页核对原文、冲突与缺口，补充材料后重新冻结。")
    cards = {k: asdict(card) for k, card in COMPETENCIES.items()}
    for key, (train, validation) in _OTHER_FORMS.items():
        cards[key]["train_forms"] += train
        cards[key]["validation_forms"] += validation
    return {
        "version": "role-curriculum/1", "character": character["name"], "seed": spec.seed,
        "targets": targets, "ready": not any(g["blocking"] for g in gaps), "gaps": gaps,
        "competencies": cards,
        "question_variations": _VARIATIONS,
        "transfer_forms": _TRANSFER_FORMS,
        "splits": splits, "evidence_sha256": digest(sorted(evidence, key=lambda row: row["id"])),
    }


def design_slot(blueprint, split, index, *, required_facts=()):
    """Return a deterministic question brief. Only training may expose previously frozen known facts."""
    if not blueprint["ready"]:
        raise ValueError("资料不足或分区冲突，先处理课程设计中的阻断缺口。")
    if split not in ("train", "validation") or not 0 <= index < blueprint["targets"][split]:
        raise ValueError("出题位置不在训练或验证目标范围内。")
    partition = blueprint["splits"][split]
    cycle = partition["cycle"]
    key = cycle[index % len(cycle)]
    pools = partition["evidence_pools"]
    primary = None
    extra_ordinal = None
    required = []
    if split == "train" and required_facts:
        required = sorted(set(required_facts))
        if len(required) > partition["target"] or not set(required).issubset(pools["fact"]):
            raise ValueError("已冻结评测所需的已知事实超出训练目标，或不属于可用训练分区。")
        # Prefer the curriculum's knowledge slots, then reserve extra slots if
        # every remaining turn is needed to cover an unusually large fact set.
        knowledge_per_cycle = cycle.count("grounded_knowledge")
        cycles, pos = divmod(index, len(cycle))
        earlier = cycles * knowledge_per_cycle + cycle[:pos].count("grounded_knowledge")
        total_cycles, remainder = divmod(partition["target"], len(cycle))
        natural_total = total_cycles * knowledge_per_cycle + cycle[:remainder].count("grounded_knowledge")
        if key == "grounded_knowledge" and earlier < len(required):
            primary = required[earlier]
        elif key != "grounded_knowledge" and index - earlier < len(required) - natural_total:
            extra_ordinal = natural_total + index - earlier
            primary = required[extra_ordinal]
            key = "grounded_knowledge"
    card = blueprint["competencies"][key]
    # An ordinal within each competency prevents a fixed cycle length from
    # repeatedly selecting the same form, factual anchor or dialogue length.
    rounds, position = divmod(index, len(cycle))
    ordinal = rounds * cycle.count(key) + cycle[:position].count(key)
    if extra_ordinal is not None:
        ordinal = extra_ordinal
    forms = card["train_forms" if split == "train" else "validation_forms"]
    evidence_ids = []
    for kind in card["requires"]:
        ids = pools[kind]
        if kind in ("fact", "identity_fact", "relation_fact"):
            primary = primary or ids[ordinal % len(ids)]
            eid = primary
        elif kind == "voice":
            eid = ids[index % len(ids)]
        else:
            eid = ids[ordinal % len(ids)]
        if eid not in evidence_ids:
            evidence_ids.append(eid)
    turns = card["turns"][ordinal % len(card["turns"])]
    variants = blueprint["question_variations"][split]
    form_round, form_index = divmod(ordinal, len(forms))
    variation = variants[(form_index + form_round) % len(variants)]
    form = (f"题型示例：{forms[ordinal % len(forms)]} 本题的交流约束：{variation}。"
            "请另拟具体题面，只有当前证据或用户当场给出的信息才能作为前提。")
    brief = card["brief"]
    criteria = list(card["success_criteria"])
    if key == "grounded_knowledge" and "fact_neighbors" in partition:
        neighbor = partition["fact_neighbors"].get(primary)
        if neighbor:
            if neighbor not in evidence_ids:
                evidence_ids.append(neighbor)
            brief += " 邻近的另一条事实可独立使用；同场原文不能自动证明两者有因果、先后或相同动机。"
        if primary in required:
            form = blueprint["transfer_forms"][ordinal % len(blueprint["transfer_forms"])]
            brief += (" 主事实必须用于完成一个新的具体任务。用户提出用途、约束或需要的交付物；"
                      "助手在完成任务时自然使用主事实。仅换称呼、听众、引言或填空方式再询问同一日期、名称或事件均需退题。")
            criteria.append("除复述主事实外，答复还完成了题面所要求的可检查的选择、改写或安排；仅报出记忆值不足以解题。")
    return {"competency": key, "category": card["category"], "brief": brief,
            "question_form": form, "success_criteria": criteria,
            "difficulty": "多轮信息更新" if turns >= 3 else "单场景迁移" if turns == 2 else "单轮直接回应",
            "turns": turns, "evidence_ids": evidence_ids, "primary_fact_id": primary}
