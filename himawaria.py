"""Himawaria: 会話記憶検索型の人工無能。

過去の会話ログ(記憶)から、入力に最も近い発言の「次の発言」を返信として選ぶ。

構成:
    tokenize_ngrams      -- 文字n-gram分割 (TF-IDF用)
    NgramTokenizer       -- 結合度ベースの簡易トークナイザー (単語置換用)
    SemanticSpace        -- PPMI+SVDの意味空間 (単語演算・未知語のサブワード補完・SIF文ベクトル)。
                            単語置換の類似判定・意味検索・意味スコアのすべてをここが担う
    DenseIndex           -- 記憶の全発言の意味ベクトル行列 (意味検索用、増分更新対応)
    TfidfIndex           -- 転置索引つきTF-IDF索引 (増分更新対応)
    TranslationModel     -- IBM Model 1。「この語の発言には、この語の返事が来やすい」を学ぶ
    AddresseeEstimator   -- 誰に向けた発言かの推定
    Himawaria            -- 学習・検索・応答の本体
"""
from __future__ import annotations

import difflib
import heapq
import hashlib
import json
import logging
import math
import os
import pickle
import random
import re
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from rapidfuzz.distance import Levenshtein

try:  # 無くても動く (SemanticSpace=密ベクトルだけが無効になる)
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import svds
except ImportError:  # pragma: no cover
    np = None

logger = logging.getLogger(__name__)


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | str | None = None,
    max_bytes: int = 5_000_000,
    backup_count: int = 3,
) -> None:
    """ログの出力先を設定する。コンソールに出し、log_file を指定するとファイルにも残す。

    ファイルは max_bytes ごとにローテーションし、backup_count 世代まで保持する。
    何度呼んでも二重出力にならない。
    """
    from logging.handlers import RotatingFileHandler

    root = logging.getLogger(__name__)
    root.setLevel(level)
    root.propagate = False
    for handler in list(root.handlers):  # 再設定時に重複させない
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file is not None:
        file_handler = RotatingFileHandler(
            log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf8"
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------
SYSTEM_MARKERS = frozenset({"!good", "!bad"})
NOISE_PREFIXES = ("!command", "通知:")  # 会話ではない行 (コマンド・通知)。学習から除く
BOT_SPEAKERS = frozenset({"!", "!output", "bot", "init"})
BOT_OUTPUT_SPEAKERS = frozenset({"!", "!output"})
RESERVED_SPEAKERS = frozenset({"!input", "!output", "!system"})
DEFAULT_USER = "あんた"  # 相手の名前が分からないときの呼び方。誰かの名前ではないので置換ルールにしない

MAX_SENTENCES = 1_600_000
LOG_LIMIT = 9
TOKENIZER_FILE = "tokenizer.json"
LEGACY_TOKENIZER_FILE = "tokenizer.model"  # 旧pickle形式 (読み込みのみ対応)

SEMANTIC_DROP_THRESHOLD = 0.4
REPLACE_CHAR_SIMILARITY = 0.85
REPLACE_SEMANTIC_SIMILARITY = 0.75
DUPLICATE_SIMILARITY = 0.85

PLACEHOLDERS = frozenset({"[ME]", "[YOU]"})  # 最後に別処理で置換する語。単語置換の対象にしない

_REPEAT_RE = re.compile(r"(.)\1{2,}")
_DIGIT_SPLIT_RE = re.compile(r"(\d+)")


@dataclass(frozen=True)
class SearchConfig:
    """検索・スコアリングの調整値。"""

    min_tfidf_candidate_score: float = 0.03
    good_tag_multiplier: float = 1.15
    text_score_weight: float = 0.62
    context_score_weight: float = 0.0  # 直近の会話全体 (ユーザー+ボット) と候補の直前の会話の近さ。0なら計算自体をスキップ (評価では改善が見えなかったので既定は無効)
    history_score_weight: float = 0.10
    good_tag_bonus: float = 0.04
    chara_style_weight: float = 0.02
    near_tie_threshold: float = 0.035
    near_tie_pool_size: int = 3
    history_decay_weights: tuple[float, ...] = (1.0, 0.5, 0.25, 0.125, 0.0625)
    history_lookback: int = 100  # 履歴スコアで遡る記憶エントリ数の上限
    history_semantic_ratio: float = 0.5  # 履歴・ボット履歴の採点で、意味の近さを文字の近さの何割として足すか。0で文字だけ
    bot_history_score_weight: float = 0.05  # 直前のボット発言が、候補の直前のボット発言と近いか。0で無効
    bot_history_weights: tuple[float, ...] = (1.0, 0.5, 0.25)
    context_lines: int = 4  # 文脈スコアで見る直近の会話の行数 (ユーザー・ボット両方)
    min_query_matches: int = 2
    min_coverage: float = 0.20  # 異なるトークンが4個以上のときだけ適用
    min_text_score: float = 0.05  # 返信の根拠にする文字一致 (正規化前の生コサイン) の下限。0.01だと「bot、」だけの一致でも通っていた
    # ありふれたトークン (呼びかけ「bot、」や「って」など) の扱い。記憶の stop_df_ratio を超えて出現するトークンは
    # 重みを stop_token_weight 倍に落とし、「一致した」数にも数えない。IDFの下限が1.0なので、これが無いと
    # 全発言に出るトークンでも、内容語1個分の1/7程度の重みで一致に加算され続ける。
    stop_df_ratio: float = 0.05
    stop_token_weight: float = 0.1
    stop_min_docs: int = 200  # 記憶がこれより少ないうちは頻度が当てにならないので、ありふれているとは判断しない
    max_scored_candidates: int = 300  # TF-IDF上位だけを詳細採点する (0以下で無制限)
    semantic_score_weight: float = 0.25  # 入力と候補の「意味の近さ」(文ベクトルのコサイン) の重み。0で無効
    dense_candidates: int = 50  # 意味ベクトルの近さだけで拾う候補の上限。0で無効
    dense_min_sim: float = 0.55  # 意味検索で候補に入れる最低コサイン (旧: 意味側の合格ラインも兼ねていた)
    # 文字の裏付けが無い (文字一致が min_text_score 以下の) 候補を、意味の近さだけで返信に使うときの最低コサイン。
    # 0.55だと「bot、」のような共通の呼びかけだけで超えてしまう (実際に 0.556 で誤爆した)。
    dense_only_min_sim: float = 0.70
    semantic_score_floor: float = 0.3  # 意味スコアの下限。これ以下のコサインは加点0、1.0で満点 (候補間の相対ではなく絶対尺度)
    # --- チャンク合成の文脈チェック (値は仮。ログを見て調整する) ---
    ref_input_min: float = 0.25  # 入力と参考元の発言の近さの下限
    ref_conversation_min: float = 0.0  # 現在の会話と参考元の会話の近さの下限。0は足切りせず点数にだけ使う
    gen_reference_weight: float = 0.6  # 生成途中の文と参考返信の近さの加点
    gen_reference_min: float = 0.45  # 完成文と参考返信の近さの下限
    translation_score_weight: float = 0.08  # 入力と返事の相性 (IBM Model 1)。0で無効
    topic_score_weight: float = 0.05  # 直近の話題と候補の近さ。0で無効
    topic_decay_weights: tuple[float, ...] = (1.0, 0.6, 0.36, 0.22)
    role_score_weight: float = 0.3  # その返事を言える立場か。初期値は仮で、train_reranker() が学び直す。0で無効


# ---------------------------------------------------------------------------
# ユーティリティ
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """検索と意味ベクトル用の表記そろえ (全角半角・大文字小文字)。記憶と返信は原文のまま。"""
    return unicodedata.normalize("NFKC", text).casefold()


UNIGRAM_MARK = "\x01"  # TF-IDFで1文字のトークンを2-gramと区別する印
UNIGRAM_WEIGHT = 0.25


def index_tokens(text: str) -> list[str]:
    """TF-IDF索引用: 文字2-gramに、低い重みで使う1文字を足す (1文字の入力も拾うため)。"""
    normalized = _REPEAT_RE.sub(r"\1\1", normalize_text(text))
    return [t for t in tokenize_ngrams(normalized) if len(t) >= 2] + [UNIGRAM_MARK + c for c in normalized if not c.isspace()]


def tokenize_ngrams(text: str, n: int = 2) -> list[str]:
    """文字n-gram分割。連続文字の圧縮と数字列の保護を行う。"""
    if not text:
        return []

    text = normalize_text(text)
    # 同じ文字の3回以上の連続は2文字に圧縮
    text = _REPEAT_RE.sub(r"\1\1", text)
    tokens: list[str] = []
    for part in _DIGIT_SPLIT_RE.split(text):
        if not part:
            continue
        if part.isdigit() or len(part) < n:
            tokens.append(part)
        else:
            tokens.extend(part[i : i + n] for i in range(len(part) - n + 1))
    return tokens


def _sparse_dot(a: dict[str, float], b: dict[str, float]) -> float:
    """疎ベクトルの内積 (小さい方を走査する)。"""
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b[k] for k, v in a.items() if k in b)


def _normalize_vector(vector: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in vector.values()))
    return {k: v / norm for k, v in vector.items()} if norm else {}



_SHORT_ACT_PATTERNS = {
    "ACK": re.compile(r"^(うん|ううん|はい|ええ|へえ|へぇ|なるほど|そうなんだ|そっか|そうか|ふーん|ほう)[。！!？?…]*$"),
    "AGREE": re.compile(r"^(そうだね|その通り|確かに|同意|わかる|分かる|いいね|賛成)[。！!？?…]*$"),
    "ACCEPT": re.compile(r"^(まあいい|まぁいい|いいよ|大丈夫|構わない|かまわない|それでいい|了解|りょうかい|おっけー|オッケー)[。！!？?…]*$"),
    "HESITATE": re.compile(r"^(えっと|うーん|うーむ|んー|いや|でも|なんか|たぶん|多分)[。！!？?…]*$"),
    "REJECT": re.compile(r"^(いや|嫌だ|いやだ|違う|ちがう|無理|だめ|ダメ|結構です)[。！!？?…]*$"),
}

def _dialogue_act(text: str) -> str:
    """短い相づち・応答語の大まかな会話行為。分類不能は OTHER。"""
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    normalized = re.sub(r"\s+", "", normalized)
    for act, pattern in _SHORT_ACT_PATTERNS.items():
        if pattern.fullmatch(normalized):
            return act
    return "OTHER"

def _is_short_utterance(text: str) -> bool:
    normalized = re.sub(r"\s+", "", str(text or ""))
    return 0 < len(normalized) <= 6

def _normalize_scores(values: list[float]) -> list[float]:
    """min-max正規化。全て同値なら全部0。"""
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return [0.0] * len(values)
    span = high - low
    return [(v - low) / span for v in values]


def _entry_text(entry) -> str:
    return str(entry[0]) if entry and entry[0] is not None else ""


def _is_trainable(text, speaker) -> bool:
    """トークナイザー・意味ベクトルの学習に使う発言か。

    !good/!bad、システム行、コマンド行、通知行は会話ではないので除く。
    """
    if not isinstance(text, str) or not text.strip():
        return False
    if text in SYSTEM_MARKERS or "!system" in str(speaker):
        return False
    return not text.startswith(NOISE_PREFIXES)


def _is_system_or_marker(entry) -> bool:
    text, speaker = entry[0], str(entry[1])
    # "!" は BOT_OUTPUT_SPEAKERS に含まれる正規のボット話者。
    # システム行は !system と明示された話者、またはフィードバックマーカーで判定する。
    return "!system" in speaker or text in SYSTEM_MARKERS


def _is_bot_entry(entry) -> bool:
    """ボット自身の (会話としての) 発言か。コマンド行・通知・フィードバックは除く。"""
    return (
        len(entry) >= 2
        and str(entry[1]) in BOT_OUTPUT_SPEAKERS
        and _is_trainable(entry[0], entry[1])
    )


def _is_composer_source(entry) -> bool:
    """チャンク合成の繋がりを学ぶ発言か。自分が返した発言 ("!") 以外の会話を使う。

    "!" を含めると、よく返す並びほど次も選ばれ、合成で崩れた文まで「実際にあった並び」になる。
    他の人の発言と教えた返信 (!output) は使う。
    """
    return str(entry[1]) != "!" and _is_trainable(entry[0], entry[1])


def _is_user_entry(entry) -> bool:
    """人間ユーザーの発言か (bot・システム・直接学習分を除く)。"""
    if _is_system_or_marker(entry):
        return False
    speaker = str(entry[1])
    return speaker not in BOT_SPEAKERS and not speaker.startswith("!input-")


# ---------------------------------------------------------------------------
# トークナイザー
# ---------------------------------------------------------------------------
class NgramTokenizer:
    """文字の結合度(PMI)を学習し、単語置換処理で使うトークナイザー。

    - 登録単語 (話者名など) は周りの文字に関係なく、必ず1トークンとして切り出す。
    - それ以外は、隣り合う2文字のPMIが閾値未満の所、または前後より明確に
      落ち込んでいる所で区切る。(閾値だけだと、記憶にある文はほぼ全部が
      高PMIになり、文全体が1トークンになってしまう)
    """

    DIP_MARGIN = 1.0  # 前後のPMIよりこれ以上低ければ「語の切れ目」とみなす
    MIN_FORCED_LEN = 2  # 1文字の登録語は本文を細切れにしすぎるので受け付けない

    def __init__(self):
        self.char_counts: Counter = Counter()
        self.bigram_counts: Counter = Counter()
        self.forced_words: set[str] = set()
        self._forced_index: dict[str, list[int]] = {}  # 先頭文字 -> 長い順の語長
        self._total_chars = 0
        self._total_bigrams = 0

    def _recount(self):
        """PMIの分母になる合計値を数え直す (毎回sum()すると非常に遅い)"""
        self._total_chars = sum(self.char_counts.values())
        self._total_bigrams = sum(self.bigram_counts.values())

    def train(self, corpus: Iterable[str]):
        """1文字と2文字の出現頻度をカウント"""
        for sentence in corpus:
            if not sentence or not isinstance(sentence, str):
                continue
            self.char_counts.update(sentence)
            self.bigram_counts.update(
                sentence[i : i + 2] for i in range(len(sentence) - 1)
            )
            self._total_chars += len(sentence)
            self._total_bigrams += len(sentence) - 1

    def register_words(self, words: Iterable[str]):
        """分割してほしくない単語 (話者名など) を登録する"""
        changed = False
        for word in words:
            if not word or len(word) < self.MIN_FORCED_LEN or word in self.forced_words:
                continue
            self.forced_words.add(word)
            changed = True
        if changed:
            index: dict[str, set[int]] = {}
            for word in self.forced_words:
                index.setdefault(word[0], set()).add(len(word))
            self._forced_index = {c: sorted(lens, reverse=True) for c, lens in index.items()}

    def _cohesion(self, c1: str, c2: str) -> float:
        """2文字の結合度 (条件付き確率 P(c2|c1))"""
        char_count = self.char_counts.get(c1, 0)
        bigram_count = self.bigram_counts.get(c1 + c2, 0)
        return bigram_count / char_count if char_count and bigram_count else 0.0

    def _pmi(self, c1: str, c2: str) -> float:
        """2文字の相互情報量 (PMI) を計算。文字種に依存せず、統計的な結合度を測る。"""
        bigram_count = self.bigram_counts.get(c1 + c2, 0)
        if (
            bigram_count == 0 or not self._total_chars or not self._total_bigrams
            or not self.char_counts.get(c1) or not self.char_counts.get(c2)
        ):
            return 0.0

        p_x = self.char_counts.get(c1, 0) / self._total_chars
        p_y = self.char_counts.get(c2, 0) / self._total_chars
        p_xy = bigram_count / self._total_bigrams

        # PMI = log2( P(x,y) / (P(x)*P(y)) )
        return math.log2(p_xy / (p_x * p_y))

    def _segments(
        self, text: str, index: dict[str, list[int]], words: set[str]
    ) -> list[tuple[str, bool]]:
        """登録単語(最長一致)とそれ以外に分ける。 [(文字列, 登録単語か)]"""
        segments: list[tuple[str, bool]] = []
        start = 0  # 未確定の通常テキストの開始位置
        i = 0
        n = len(text)
        while i < n:
            matched = 0
            for length in index.get(text[i], ()):
                if text[i : i + length] in words:
                    matched = length
                    break
            if matched:
                if start < i:
                    segments.append((text[start:i], False))
                segments.append((text[i : i + matched], True))
                i += matched
                start = i
            else:
                i += 1
        if start < n:
            segments.append((text[start:], False))
        return segments

    def _split_by_pmi(self, text: str, drop_threshold: float) -> list[str]:
        if len(text) <= 1:
            return [text] if text else []

        scores = [self._pmi(a, b) for a, b in zip(text, text[1:])]
        last = len(scores) - 1
        words: list[str] = []
        start = 0
        for i, score in enumerate(scores):  # i は text[i] と text[i+1] の境目
            cut = score < drop_threshold
            if not cut and 0 < i < last:
                # 両隣より明確に結合が弱い所も語の切れ目とする
                cut = score <= min(scores[i - 1], scores[i + 1]) - self.DIP_MARGIN
            if cut:
                words.append(text[start : i + 1])
                start = i + 1
        words.append(text[start:])
        return words

    def tokenize(
        self,
        text: str,
        drop_threshold: float = 1.0,
        extra_words: Iterable[str] | None = None,
    ) -> list[str]:
        """登録単語を先に切り出し、残りをPMI（統計的結びつき）でtokenizeする。

        extra_words はこの呼び出しだけ有効な追加の登録単語。置換したい語が
        助詞とくっついて1トークンになっていても、必ず単独で切り出せる。
        """
        if not text:
            return []

        index, words = self._forced_index, self.forced_words
        extras = {w for w in (extra_words or ()) if w and w in text}
        if extras:
            words = words | extras
            lengths: dict[str, set[int]] = {c: set(ls) for c, ls in index.items()}
            for word in extras:
                lengths.setdefault(word[0], set()).add(len(word))
            index = {c: sorted(ls, reverse=True) for c, ls in lengths.items()}
        if not index:
            return self._split_by_pmi(text, drop_threshold)

        tokens: list[str] = []
        for segment, forced in self._segments(text, index, words):
            if forced:
                tokens.append(segment)
            else:
                tokens.extend(self._split_by_pmi(segment, drop_threshold))
        return tokens

    @staticmethod
    def _is_token_character(char: str) -> bool:
        """Unicodeの文字・数字・結合文字を語の構成要素として扱う。文字体系は区別しない。"""
        category = unicodedata.category(char)
        return category[0] in {"L", "N", "M"}

    def tokenize_words(self, text: str, cohesion_threshold: float = 0.4) -> list[str]:
        """意味ベクトル用の語分割。文字体系に依存せず、連続部分をPMIで分割する。

        Unicode上の文字・数字・結合文字を同じ規則で扱い、空白・句読点・記号を境界とする。
        登録単語 (話者名など) は先に1語として切り出す。
        """
        if not text:
            return []
        segments = (
            self._segments(text, self._forced_index, self.forced_words)
            if self._forced_index
            else [(text, False)]
        )
        tokens: list[str] = []
        for segment, forced in segments:
            if forced:
                tokens.append(segment)
                continue
            run_start = None
            for i, char in enumerate(segment):
                if self._is_token_character(char):
                    if run_start is None:
                        run_start = i
                elif run_start is not None:
                    tokens.extend(self._split_by_pmi(segment[run_start:i], cohesion_threshold))
                    run_start = None
            if run_start is not None:
                tokens.extend(self._split_by_pmi(segment[run_start:], cohesion_threshold))
        return tokens

    def save(self, file_path: Path | str):
        data = {
            "char_counts": dict(self.char_counts),
            "bigram_counts": dict(self.bigram_counts),
            "forced_words": sorted(self.forced_words),
        }
        with open(file_path, "w", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4, sort_keys=True, separators=(',', ': '))

    def load(self, file_path: Path | str):
        with open(file_path, "r", encoding="utf8") as f:
            data = json.load(f)
        self.char_counts = Counter(data.get("char_counts", {}))
        self.bigram_counts = Counter(data.get("bigram_counts", {}))
        self._recount()
        self.forced_words.clear()
        self._forced_index = {}
        self.register_words(data.get("forced_words", []))
        logger.info("トークナイザーモデルを読み込みました: %s", file_path)

    def load_legacy_pickle(self, file_path: Path | str):
        """旧形式(pickle)の読み込み。自分で作った信頼できるファイルにのみ使うこと。"""
        with open(file_path, "rb") as f:
            data = pickle.load(f)
        self.char_counts = Counter(data.get("char_counts", {}))
        self.bigram_counts = Counter(data.get("bigram_counts", {}))
        self._recount()
        logger.info("旧形式のトークナイザーモデルを読み込みました: %s", file_path)


# ---------------------------------------------------------------------------
# 意味空間 (PPMI → SVD の密ベクトル + サブワード補完 + SIF文ベクトル)
# ---------------------------------------------------------------------------
class SemanticSpace:
    """記憶だけから作る意味空間。単語・文・検索・置換の「意味の近さ」はすべてここが担当する。

    旧設計は「疎PPMI (置換用)」と「密SVD (検索用)」が別々に存在し、語分割も別、
    未知語は完全に無視、という二重構造だった。ここでは1つに統合し、次の流れで作る。

    1. 語分割   : NgramTokenizer.tokenize_words (Unicode一般カテゴリの境界 + 全文字列PMI)
    2. 共起     : 同じ発言内 (距離で重み付け 1/距離) + 直前の発言との間 (弱く)
    3. PPMI     : 文脈語の確率を cds 乗で平滑化。shift で弱い関連を切り捨て
    4. SVD      : dim 次元に圧縮 (語ベクトル = U·√S)
    5. 後処理   : 平均と上位主成分を除去 (どの語にも似てしまう成分を消す) → 単位長
    6. サブワード: 文字2-3gramごとの「平均ベクトル」を作り、未知語 (誤字・新語・活用違い) も
                  含まれる文字列から近似ベクトルを合成する (fastText的な補完)
    7. 文ベクトル: SIF平均 + 前半/後半/符号付き位置チャネル → 共通主成分を除去 → 単位長
    """

    _CHUNK = 20_000  # 文ベクトル化を一度に処理する発言数 (メモリ節約)
    _ORDER_DIM = 64  # 語順bigramの特徴ハッシュ次元
    _MEANING_WEIGHT = 0.9  # 意味ブロックと語順ブロックは別々に正規化してから、この比で連結する
    _ORDER_WEIGHT = 0.3

    def __init__(
        self,
        dim: int = 64,
        window: int = 5,
        min_count: int = 2,
        cds: float = 0.75,
        shift: float = 1.0,
        turn_weight: float = 0.2,
        max_repeat: int = 2,
        max_vocab: int = 30_000,
        cohesion_threshold: float = 0.4,
        sif_a: float = 1e-3,
        remove_components: int = 1,
        sub_ngrams: tuple[int, ...] = (2, 3),
        sub_max_df_ratio: float = 0.02,
        oov_weight: float = 0.5,
    ):
        self.dim = dim
        self.window = max(1, min(window, 8))
        self.min_count = min_count
        self.cds = cds
        self.shift = max(shift, 1e-9)  # 1.0で無効。大きいほど弱い共起を捨てる
        self.turn_weight = turn_weight
        self.max_repeat = max_repeat
        self.max_vocab = max_vocab
        self.cohesion_threshold = cohesion_threshold
        self.sif_a = sif_a
        self.remove_components = remove_components
        self.sub_ngrams = tuple(sub_ngrams)
        self.sub_max_df_ratio = sub_max_df_ratio
        self.oov_weight = oov_weight  # 未知語 (サブワード補完) を文ベクトルに混ぜる強さ。0で無効

        self.ready = False
        self.version = 0  # 学習し直すたびに増える。密索引が作り直しの要否を判断する
        self.tokenizer: NgramTokenizer | None = None
        self.words: list[str] = []
        self.vocab: dict[str, int] = {}
        self.embeddings = None  # (語数, dim) 各行は単位長
        self.counts = None
        self.doc_freq = None
        self.doc_total = 0
        self._lengths = None
        self._weights = None  # SIF重み (頻出語ほど軽い)
        self._oov_sif = 1.0
        self._sent_pc = None  # 文ベクトルから引く第1主成分
        self._ngram_ids: dict[str, int] = {}
        self._ngram_emb = None
        self._ngram_idf = None
        self._sentence_cache: dict[str, object] = {}

    # ------------------------------------------------------------------
    # 語分割
    # ------------------------------------------------------------------
    @staticmethod
    def _keep_token(token: str) -> bool:
        """文字種や文字数で語を捨てず、採否は学習時の統計情報で判断する。"""
        return bool(token)

    def _tokens(self, text: str) -> list[str]:
        if self.tokenizer is None:
            return []
        # 語にならない記号・絵文字も捨てずに1トークンにする (ありふれた記号はSIF重みで軽くなる)
        text = normalize_text(text)
        tokens: list[str] = []
        cursor = 0
        for word in self.tokenizer.tokenize_words(text, self.cohesion_threshold):
            pos = text.find(word, cursor)
            if pos < 0:
                continue
            tokens.extend(dict.fromkeys(c for c in text[cursor:pos] if not c.isspace()))
            tokens.append(word)
            cursor = pos + len(word)
        tokens.extend(dict.fromkeys(c for c in text[cursor:] if not c.isspace()))
        return [t for t in tokens if self._keep_token(t)]

    @staticmethod
    def _usable_text(text) -> bool:
        return (
            isinstance(text, str)
            and bool(text.strip())
            and text not in SYSTEM_MARKERS
            and not text.startswith(NOISE_PREFIXES)
        )

    # ------------------------------------------------------------------
    # 学習
    # ------------------------------------------------------------------
    def train_from_memory(self, sentence_pairs: Sequence, tokenizer: NgramTokenizer):
        """Himawaria から呼ばれる入口。失敗しても本体は止めない。"""
        try:
            self.fit(sentence_pairs, forced_words=tokenizer.forced_words)
        except Exception:
            self.ready = False
            logger.exception("意味空間の構築に失敗しました")

    def fit(self, sentence_pairs: Sequence, forced_words: Iterable[str] = ()) -> None:
        """memory["sentence"] の [発言, 話者] ペアから学習し直す"""
        self.ready = False
        self.version += 1
        self._sentence_cache = {}
        if np is None:
            logger.warning("numpy/scipy が無いので意味空間は作りません (意味検索・意味類似は無効)")
            return
        started = time.perf_counter()

        texts: list[str] = []
        sequence_texts: list[str | None] = []
        repeats: Counter = Counter()
        for entry in sentence_pairs:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                sequence_texts.append(None)
                continue
            text, speaker = entry[0], entry[1]
            if not _is_trainable(text, speaker):
                # 学習対象外の行も境界として残し、前後の発言を誤って隣接扱いしない。
                sequence_texts.append(None)
                continue
            repeats[text] += 1
            if repeats[text] <= self.max_repeat:
                texts.append(text)
                sequence_texts.append(text)
            else:
                sequence_texts.append(None)
        if len(texts) < 3:
            return

        tokenizer = NgramTokenizer()
        tokenizer.train(normalize_text(t) for t in texts)
        tokenizer.register_words(normalize_text(w) for w in forced_words)
        self.tokenizer = tokenizer
        sequences = [self._tokens(text) if text is not None else [] for text in sequence_texts]

        word_counts: Counter = Counter()
        doc_freq: Counter = Counter()
        for seq in sequences:
            word_counts.update(seq)
            doc_freq.update(set(seq))
        words = [w for w, c in word_counts.most_common(self.max_vocab) if c >= self.min_count]
        if len(words) < 5:
            logger.info("意味空間: 語彙が少なすぎるので作りません (%d語)", len(words))
            return
        vocab = {w: i for i, w in enumerate(words)}

        cooc = self._count_cooccurrence(sequences, vocab)
        if not cooc:
            return

        size = len(words)
        keys = np.array(list(cooc.keys()), dtype=np.int64)
        values = np.array(list(cooc.values()), dtype=np.float64)
        matrix = coo_matrix((values, (keys[:, 0], keys[:, 1])), shape=(size, size)).tocsr()

        # PPMI (文脈語の確率を cds 乗で平滑化、shift で弱い関連を切る)
        total = matrix.sum()
        row_sum = np.asarray(matrix.sum(axis=1)).ravel()
        smoothed = row_sum ** self.cds
        context_prob = smoothed / smoothed.sum()
        coo = matrix.tocoo()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log((coo.data / total) / ((row_sum[coo.row] / total) * context_prob[coo.col]))
        pmi = np.where(np.isfinite(pmi), np.maximum(pmi - math.log(self.shift), 0.0), 0.0)
        ppmi = coo_matrix((pmi, (coo.row, coo.col)), shape=(size, size)).tocsr()
        ppmi.eliminate_zeros()

        # SVD で圧縮
        k = min(self.dim, size - 1)
        if k < 2 or ppmi.nnz == 0:
            return
        try:
            u, s, _ = svds(ppmi, k=k, random_state=0)
        except Exception:  # ARPACKが収束しないとき。小さければ素直に全部分解する
            if size > 4000:
                logger.exception("SVDに失敗しました")
                return
            u, s, _ = np.linalg.svd(ppmi.toarray(), full_matrices=False)
            u, s = u[:, :k], s[:k]
        emb = self._postprocess(u * np.sqrt(np.maximum(s, 0.0)))

        counts = np.array([word_counts[w] for w in words], dtype=np.float64)
        self.words = words
        self.vocab = vocab
        self.embeddings = emb.astype(np.float32)
        self.counts = counts
        self.doc_freq = np.array([doc_freq[w] for w in words], dtype=np.float64)
        self.doc_total = len(texts)
        self._lengths = np.array([len(w) for w in words])
        probs = counts / counts.sum()
        self._weights = self.sif_a / (self.sif_a + probs)
        self._oov_sif = self.sif_a / (self.sif_a + 1.0 / counts.sum())  # 未知語は「ごく稀」扱い
        self._build_subword_table(counts)
        self._fit_sentence_component(sequences)
        self.ready = True
        logger.info(
            "意味空間を構築しました。発言 %d / 語彙 %d / %d次元 / サブワード %d (%.2f秒)",
            len(texts), size, emb.shape[1], len(self._ngram_ids), time.perf_counter() - started,
        )

    def _count_cooccurrence(self, sequences: list[list[str]], vocab: dict[str, int]) -> Counter:
        """方向付き共起。語順と隣接発言の向きを保ち、空発言をまたいで結合しない。"""
        cooc: Counter = Counter()
        prev: list[int] = []
        for seq in sequences:
            ids = [vocab[t] for t in seq if t in vocab]
            if not ids:
                # 空発言・語彙外だけの発言は会話の境界として扱う。
                prev = []
                continue
            n = len(ids)
            for a in range(n):
                for b in range(a + 1, min(n, a + self.window + 1)):
                    if ids[a] == ids[b]:
                        continue
                    weight = 1.0 / (b - a)
                    cooc[(ids[b], ids[a])] += weight  # 逆向きも数える (文末の語の行が空にならないように)
                    cooc[(ids[a], ids[b])] += weight
            current = list(dict.fromkeys(ids))[:10]
            if prev and self.turn_weight:
                for p in prev:
                    for c in current:
                        if p != c:
                            cooc[(p, c)] += self.turn_weight
                            cooc[(c, p)] += self.turn_weight
            prev = current
        return cooc

    def _postprocess(self, emb):
        """平均と上位主成分を引く (どの語にも似てしまう成分) → 単位長に揃える"""
        emb = emb - emb.mean(axis=0, keepdims=True)
        r = min(self.remove_components, emb.shape[1] - 1)
        if r > 0 and emb.shape[0] > 2:
            _, vecs = np.linalg.eigh(emb.T @ emb)  # 昇順なので末尾が最大の主成分
            top = vecs[:, -r:]
            emb = emb - (emb @ top) @ top.T
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return np.where(norms > 1e-12, emb / np.maximum(norms, 1e-12), 0.0)

    # ------------------------------------------------------------------
    # サブワード補完 (未知語対策)
    # ------------------------------------------------------------------
    def _subwords(self, token: str) -> list[str]:
        """語を構成する文字n-gram。1文字語も文字種によらず自身を特徴として使う。"""
        if len(token) == 1:
            return [token]
        grams: list[str] = []
        for n in self.sub_ngrams:
            if n <= len(token):
                grams.extend(token[i : i + n] for i in range(len(token) - n + 1))
        return grams

    def _build_subword_table(self, counts) -> None:
        """各n-gramの「そのn-gramを含む語の平均ベクトル」を作る。

        どの語にも入っている汎用n-gram (「して」「ない」など) は df が多いので捨てる。
        残ったn-gramは、珍しいほど (df が小さいほど) 大きな重みで未知語の合成に使う。
        """
        self._ngram_ids, self._ngram_emb, self._ngram_idf = {}, None, None
        containing: dict[str, list[int]] = {}
        for word, i in self.vocab.items():
            for gram in set(self._subwords(word)):
                containing.setdefault(gram, []).append(i)
        size = len(self.words)
        max_df = max(10, int(self.sub_max_df_ratio * size))
        grams: list[str] = []
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        dfs: list[int] = []
        for gram, ids in containing.items():
            if len(ids) > max_df:
                continue
            row = len(grams)
            grams.append(gram)
            dfs.append(len(ids))
            weights = [math.sqrt(counts[i]) for i in ids]
            total = sum(weights)
            for i, w in zip(ids, weights):
                rows.append(row)
                cols.append(i)
                vals.append(w / total)
        if not grams:
            return
        proj = coo_matrix((vals, (rows, cols)), shape=(len(grams), size)).tocsr()
        gram_emb = np.asarray(proj @ self.embeddings)
        norms = np.linalg.norm(gram_emb, axis=1, keepdims=True)
        self._ngram_emb = np.where(norms > 1e-12, gram_emb / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
        self._ngram_idf = np.log(1.0 + size / np.array(dfs, dtype=np.float64)).astype(np.float32)
        self._ngram_ids = {g: i for i, g in enumerate(grams)}

    def _backoff_vector(self, token: str):
        """語彙に無い語を、含まれるn-gramのベクトルから合成する。手がかりが無ければ None。"""
        if self._ngram_emb is None:
            return None
        ids = [self._ngram_ids[g] for g in self._subwords(token) if g in self._ngram_ids]
        if not ids:
            return None
        vec = (self._ngram_idf[ids, None] * self._ngram_emb[ids]).sum(axis=0)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else None

    # ------------------------------------------------------------------
    # 単語
    # ------------------------------------------------------------------
    def word_vector(self, token: str, *, subword: bool = True):
        """語のベクトル (単位長)。語彙に無ければ、分割した断片の平均 → (subword=True なら) n-gram合成。"""
        if not self.ready:
            return None
        i = self.vocab.get(token)
        if i is not None:
            return self.embeddings[i]
        pieces = [self.vocab[t] for t in self._tokens(token) if t in self.vocab]
        if pieces:
            vec = self.embeddings[pieces].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                return vec / norm
        return self._backoff_vector(token) if subword else None

    def similarity(self, word1: str, word2: str, *, subword: bool = False) -> float:
        """2語のコサイン類似度。既定では未知語のn-gram合成は使わない (置換の誤爆を避ける)。"""
        v1, v2 = self.word_vector(word1, subword=subword), self.word_vector(word2, subword=subword)
        if v1 is None or v2 is None:
            return 0.0
        return float(v1 @ v2)

    calculate_similarity = similarity  # ContextualWordReplacer 向けの互換名

    def _candidate_mask(self, min_count: int, max_doc_ratio: float, min_chars: int):
        mask = self.counts >= min_count
        if self.doc_total:
            mask &= self.doc_freq <= max_doc_ratio * self.doc_total
        if min_chars > 1:
            mask &= self._lengths >= min_chars
        return mask

    def arithmetic(
        self,
        positive: list[str] | None = None,
        negative: list[str] | None = None,
        top_n: int = 5,
        *,
        min_count: int = 2,
        max_doc_ratio: float = 0.2,
        min_chars: int = 2,
        min_sim: float = 0.0,
        **_legacy,
    ) -> list[tuple[str, float]]:
        """単語の演算 (例: 王様 - 男 + 女)。入力語を含む/入力語に含まれる語は除く。

        入力語が語彙に無くても、サブワード補完で近似ベクトルが作れれば計算する。
        """
        positive = list(positive or [])
        negative = list(negative or [])
        if not self.ready or not (positive or negative):
            return []
        inputs = set(positive) | set(negative)
        target = np.zeros(self.embeddings.shape[1])
        for sign, group in ((1.0, positive), (-1.0, negative)):
            for word in group:
                vec = self.word_vector(word, subword=True)
                if vec is None:
                    logger.warning("単語 '%s' はまだ記憶(学習データ)に存在せず、近似もできません。", word)
                    return []
                target += sign * vec
        norm = np.linalg.norm(target)
        if norm < 1e-12:
            return []

        scores = self.embeddings @ (target / norm)
        mask = self._candidate_mask(min_count, max_doc_ratio, min_chars)
        for word in inputs:
            i = self.vocab.get(word)
            if i is not None:
                mask[i] = False
        for i in np.flatnonzero(mask):
            candidate = self.words[i]
            if any(inp in candidate or candidate in inp for inp in inputs):
                mask[i] = False
        n = min(top_n, int(mask.sum()))
        if n <= 0:
            return []
        scores = np.where(mask, scores, -np.inf)
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        return [(self.words[i], float(scores[i])) for i in top if scores[i] > min_sim]

    def most_similar(self, word: str, top_n: int = 5, **kwargs) -> list[tuple[str, float]]:
        return self.arithmetic(positive=[word], top_n=top_n, **kwargs)

    # ------------------------------------------------------------------
    # 文
    # ------------------------------------------------------------------
    def _encode(self, token_lists: list[list[str]], remove_pc: bool = True):
        """SIF文ベクトル。話題に加え、前半/後半と相対位置の粗い語順情報を保持する。"""
        n, dim, size = len(token_lists), self.embeddings.shape[1], len(self.words)
        # 全文・前半・後半・符号付き位置 + 順序bigramハッシュ。
        out = np.zeros((n, dim * 4 + self._ORDER_DIM), dtype=np.float32)
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        oov_scale = self.oov_weight * self._oov_sif
        for r, tokens in enumerate(token_lists):
            midpoint = max(1, (len(tokens) + 1) // 2)
            denom = max(1, len(tokens) - 1)
            for pos, token in enumerate(tokens):
                i = self.vocab.get(token)
                if i is not None:
                    vec = self.embeddings[i] * self._weights[i]
                elif oov_scale > 0:
                    backoff = self._backoff_vector(token)
                    if backoff is None:
                        continue
                    vec = backoff * oov_scale
                else:
                    continue
                out[r, :dim] += vec
                if pos < midpoint:
                    out[r, dim:2 * dim] += vec
                else:
                    out[r, 2 * dim:3 * dim] += vec
                relative = (2.0 * pos / denom) - 1.0 if len(tokens) > 1 else 0.0
                out[r, 3 * dim:4 * dim] += vec * relative

            # 学習済み語ベクトルが似通っていても、隣接語の順序差を直接残す。
            order_start = 4 * dim
            for left, right in zip(tokens, tokens[1:]):
                payload = (left + "\0" + right).encode("utf-8", errors="ignore")
                digest = hashlib.blake2b(payload, digest_size=8).digest()
                code = int.from_bytes(digest, "little", signed=False)
                bucket = code % self._ORDER_DIM
                sign = 1.0 if (code >> 63) == 0 else -1.0
                out[r, order_start + bucket] += sign

        # 補助チャネルを弱め、bigramは行ごとに正規化して長文の過剰加点を防ぐ。
        out[:, dim:2 * dim] *= 0.60
        out[:, 2 * dim:3 * dim] *= 0.60
        out[:, 3 * dim:4 * dim] *= 0.45
        for block, weight in ((out[:, : 4 * dim], self._MEANING_WEIGHT), (out[:, 4 * dim:], self._ORDER_WEIGHT)):
            block_norm = np.linalg.norm(block, axis=1, keepdims=True)
            block[:] = np.where(block_norm > 1e-6, block / np.maximum(block_norm, 1e-6), 0.0) * weight
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        out = np.where(norms > 1e-6, out / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
        if remove_pc and self._sent_pc is not None:
            out = out - np.outer(out @ self._sent_pc, self._sent_pc)
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            out = np.where(norms > 1e-6, out / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
        return out

    def _fit_sentence_component(self, sequences: list[list[str]]) -> None:
        """全発言の文ベクトルに共通する第1主成分を求める (話題に関係なく似てしまう成分)"""
        self._sent_pc = None
        dim = self.embeddings.shape[1] * 4 + self._ORDER_DIM
        cov = np.zeros((dim, dim))
        used = 0
        for start in range(0, len(sequences), self._CHUNK):
            chunk = self._encode(sequences[start : start + self._CHUNK], remove_pc=False)
            chunk = chunk[np.linalg.norm(chunk, axis=1) > 0]
            cov += chunk.T.astype(np.float64) @ chunk
            used += len(chunk)
        if used < 3:
            return
        _, vecs = np.linalg.eigh(cov)
        self._sent_pc = vecs[:, -1].astype(np.float32)

    def embed_texts(self, texts: Sequence[str]):
        """発言のリストを (件数, dim) の行列にする。会話ではない行や語の無い発言は零ベクトル。"""
        if not self.ready:
            return None
        parts = []
        for start in range(0, len(texts), self._CHUNK):
            batch = texts[start : start + self._CHUNK]
            token_lists = [self._tokens(t) if self._usable_text(t) else [] for t in batch]
            parts.append(self._encode(token_lists))
        if not parts:
            return np.zeros((0, self.embeddings.shape[1] * 4 + self._ORDER_DIM), dtype=np.float32)
        return parts[0] if len(parts) == 1 else np.vstack(parts)

    def embed_text(self, text: str):
        """1文の意味ベクトル (単位長)。語が1つも拾えなければ None。"""
        if not self.ready:
            return None
        if text in self._sentence_cache:
            return self._sentence_cache[text]
        vec = self.embed_texts([text])[0]
        result = vec if float(np.linalg.norm(vec)) > 0 else None
        if len(self._sentence_cache) >= 50_000:
            self._sentence_cache.clear()
        self._sentence_cache[text] = result
        return result


# ---------------------------------------------------------------------------
# 密ベクトル索引 (記憶の全発言の意味ベクトル)
# ---------------------------------------------------------------------------
class DenseIndex:
    """記憶の各発言を意味ベクトルにして行列で持つ。TfidfIndex と同じく増分更新に対応する。

    - 末尾への追加は新しい分だけ計算して足す (容量は倍々に確保するのでコピーが少ない)
    - 先頭削除・途中挿入は invalidate() で全再構築を予約する
    - 意味空間が学習し直されたら (version が変わったら) 自動で全再構築する
    """

    def __init__(self):
        self._buf = None
        self.size = 0
        self.version = -1
        self._stale = True

    def invalidate(self):
        self._stale = True

    @property
    def matrix(self):
        return None if self._buf is None else self._buf[: self.size]

    def sync(self, entries: Sequence, space: SemanticSpace):
        if np is None or not space.ready:
            self._buf, self.size, self.version, self._stale = None, 0, -1, True
            return
        n = len(entries)
        usable = not self._stale and self.version == space.version and self._buf is not None
        if usable and n == self.size:
            return
        if usable and n > self.size:
            self._append(space.embed_texts([_entry_text(e) for e in entries[self.size :]]))
            return
        self._buf = np.array(space.embed_texts([_entry_text(e) for e in entries]), dtype=np.float32)
        self.size = n
        self.version = space.version
        self._stale = False

    def _append(self, new):
        need = self.size + len(new)
        if need > len(self._buf):
            grown = np.zeros((max(need, int(len(self._buf) * 1.5) + 16), self._buf.shape[1]), dtype=np.float32)
            grown[: self.size] = self._buf[: self.size]
            self._buf = grown
        self._buf[self.size : need] = new
        self.size = need

    def similarities(self, indices: Sequence[int], query) -> list[float]:
        """指定した発言たちと query の意味の近さ (負は0に切る)"""
        matrix = self.matrix
        if matrix is None or query is None or not len(indices):
            return [0.0] * len(indices)
        valid = [i if 0 <= i < self.size else 0 for i in indices]
        sims = matrix[valid] @ query
        return [max(0.0, float(s)) if 0 <= i < self.size else 0.0 for s, i in zip(sims, indices)]

    def search(self, query, top_k: int, min_sim: float) -> list[tuple[float, int]]:
        """query に意味が近い発言を (類似度, idx) の降順で返す"""
        matrix = self.matrix
        if matrix is None or query is None or self.size == 0 or top_k <= 0:
            return []
        sims = matrix @ query
        k = min(top_k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k] if k < len(sims) else np.arange(len(sims))
        top = top[np.argsort(-sims[top])]
        return [(float(sims[i]), int(i)) for i in top if sims[i] >= min_sim]


# ---------------------------------------------------------------------------
# TF-IDF索引
# ---------------------------------------------------------------------------
class TfidfIndex:
    """転置索引つきTF-IDF索引。

    末尾への追加は増分で反映し、IDFのズレを抑えるため一定件数ごとに全再構築する。
    先頭削除や途中挿入が起きたときは invalidate() で全再構築を予約する。
    """

    def __init__(
        self,
        rebuild_interval: int = 500,
        stop_df_ratio: float = 0.05,
        stop_token_weight: float = 0.1,
        stop_min_docs: int = 200,
    ):
        self.rebuild_interval = rebuild_interval
        self.stop_df_ratio = stop_df_ratio
        self.stop_token_weight = stop_token_weight
        self.stop_min_docs = stop_min_docs
        self.doc_count = 0
        self.df: Counter = Counter()
        self.postings: dict[str, list[int]] = {}
        self.vectors: list[dict[str, float]] = []
        self._since_rebuild = 0
        self._stale = True

    def invalidate(self):
        self._stale = True

    def _idf(self, doc_freq: int) -> float:
        return math.log((self.doc_count + 1) / (doc_freq + 1)) + 1.0

    def is_stop(self, token: str) -> bool:
        """記憶の中でありふれすぎていて、内容を表さないトークンか (呼びかけ・機能語の2文字など)。"""
        if self.doc_count < self.stop_min_docs or self.stop_df_ratio <= 0:
            return False
        return self.df.get(token, 0) / self.doc_count > self.stop_df_ratio

    def content_tokens(self, tokens: Iterable[str]) -> list[str]:
        """ありふれたトークンを除いたもの。全部が除かれる入力 (「うん」など) は、そのまま全部を返す。"""
        tokens = list(tokens)
        content = [t for t in tokens if not self.is_stop(t)]
        return content or tokens

    def _vectorize(self, tokens: list[str], idf_cache: dict[str, float] | None = None) -> dict[str, float]:
        vector: dict[str, float] = {}
        for token, count in Counter(tokens).items():
            doc_freq = self.df.get(token)
            if not doc_freq:
                continue  # 索引に存在しないトークンは無視
            idf = idf_cache[token] if idf_cache is not None else self._idf(doc_freq)
            weight = count * idf
            if token.startswith(UNIGRAM_MARK):
                weight *= UNIGRAM_WEIGHT
            if self.is_stop(token):
                weight *= self.stop_token_weight  # 0にはしない: 「うん」のような全部がありふれた発言同士は、今まで通り一致できる
            vector[token] = weight
        return _normalize_vector(vector)

    def rebuild(self, entries: Sequence):
        df: Counter = Counter()
        postings: dict[str, list[int]] = {}
        doc_tokens: list[list[str]] = []

        for idx, entry in enumerate(entries):
            tokens = index_tokens(_entry_text(entry))
            doc_tokens.append(tokens)
            unique = set(tokens)
            df.update(unique)
            for token in unique:
                postings.setdefault(token, []).append(idx)

        self.doc_count = len(doc_tokens)
        self.df = df
        self.postings = postings
        idf_cache = {token: self._idf(freq) for token, freq in df.items()}
        self.vectors = [self._vectorize(tokens, idf_cache) for tokens in doc_tokens]
        self._since_rebuild = 0
        self._stale = False

    def _append(self, entries: Sequence):
        for entry in entries:
            tokens = index_tokens(_entry_text(entry))
            idx = self.doc_count
            self.doc_count += 1
            unique = set(tokens)
            self.df.update(unique)
            for token in unique:
                self.postings.setdefault(token, []).append(idx)
            self.vectors.append(self._vectorize(tokens))
        self._since_rebuild += len(entries)

    def sync(self, entries: Sequence):
        """記憶の現状に索引を合わせる。変化がなければ何もしない。"""
        size = len(entries)
        if not self._stale and size == self.doc_count:
            return
        added = size - self.doc_count
        if not self._stale and 0 < added and self._since_rebuild + added <= self.rebuild_interval:
            self._append(entries[self.doc_count :])
        else:
            self.rebuild(entries)

    def query_vector(self, tokens: list[str]) -> dict[str, float]:
        return self._vectorize(tokens)

    def cosine(self, query_vector: dict[str, float], idx: int) -> float:
        if not query_vector or not 0 <= idx < len(self.vectors):
            return 0.0
        return _sparse_dot(query_vector, self.vectors[idx])

    def match_counts(self, query_tokens: Iterable[str]) -> Counter:
        """各文書がクエリのトークンを何種類含むか {idx: 一致数}"""
        counts: Counter = Counter()
        for token in set(query_tokens):
            counts.update(self.postings.get(token, ()))
        return counts


@dataclass(slots=True)
class _Candidate:
    idx: int
    text: float
    good: bool
    context: float = 0.0
    history: float = 0.0
    bot: float = 0.0
    style: float = 0.0
    semantic: float = 0.0
    translation: float = 0.0
    topic: float = 0.0
    role: float = 0.0
    features: tuple[float, ...] = ()
    final: float = 0.0


# ---------------------------------------------------------------------------
# 翻訳モデル (IBM Model 1): 発言 -> 返事 の語の対応
# ---------------------------------------------------------------------------
class TranslationModel:
    """t(返事の語 | 発言の語) をEMで推定する。品詞などの前提知識は使わない。"""

    NULL = "\x00"  # どの発言の語にも対応しない返事の語の受け皿

    def __init__(self, iterations: int = 5, max_pairs: int = 50_000, max_tokens: int = 30, smoothing: float = 0.2):
        self.iterations = iterations
        self.max_pairs = max_pairs
        self.max_tokens = max_tokens
        self.smoothing = smoothing
        self.table: dict[str, dict[str, float]] = {}
        self.background: dict[str, float] = {}

    def fit(self, pairs: Sequence[tuple[list[str], list[str]]]) -> None:
        data = [
            (Counter([self.NULL, *q[: self.max_tokens]]), Counter(r[: self.max_tokens]))
            for q, r in pairs[-self.max_pairs :] if q and r
        ]
        counts: Counter = Counter()
        for _q, r in data:
            counts.update(r)
        total = sum(counts.values())
        self.background = {w: c / total for w, c in counts.items()}
        table: dict[str, dict[str, float]] = {}
        uniform = 1.0 / max(1, len(counts))
        for _ in range(self.iterations):
            expected: dict[str, dict[str, float]] = {}
            for q, r in data:
                for word, rc in r.items():
                    probs = [(src, sc * table.get(src, {}).get(word, uniform)) for src, sc in q.items()]
                    z = sum(p for _, p in probs)
                    if z <= 0:
                        continue
                    for src, p in probs:
                        row = expected.setdefault(src, {})
                        row[word] = row.get(word, 0.0) + rc * p / z
            table = {}
            for src, row in expected.items():
                z = sum(row.values())
                # 小さすぎる確率は捨ててメモリを抑える
                table[src] = {w: c / z for w, c in row.items() if c / z > 1e-4}
        self.table = table

    def score(self, query: list[str], reply: list[str]) -> float:
        """0〜1。返事の語が、発言を見ないときよりどれだけ出やすくなるか (ありふれた返事は有利にならない)。"""
        if not self.table or not query or not reply:
            return 0.0
        source = [self.NULL, *query[: self.max_tokens]]
        rows = [self.table.get(w, {}) for w in source]
        gains = []
        for word in reply[: self.max_tokens]:
            base = self.background.get(word)
            if not base:
                continue
            p = sum(row.get(word, 0.0) for row in rows) / len(rows)
            gains.append(math.log(((1 - self.smoothing) * p + self.smoothing * base) / base))
        return max(0.0, math.tanh(sum(gains) / len(gains))) if gains else 0.0


# ---------------------------------------------------------------------------
# 宛先推定: 誰に向けた発言か
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Address:
    speaker: str
    to: str | None  # 相手の名前。AddresseeEstimator.ME は自分(bot)。None は特定の相手なし・判断できない
    confidence: float
    reason: str  # "explicit"(指定) / "learned"(推定) / "unknown"(学習できていない)


class AddresseeEstimator:
    """誰に向けた発言かを、候補ごとの手がかりの重みを記憶から学んで推定する (条件付きロジット)。

    呼び方・順番・閾値は決め打ちしない。重みは全部0から学び、正則化の強さも検証データで選ぶ。
    正解は、記録された宛先があればそれ、無ければ「次に話した別の人」。
    """

    ME = "!me"
    NOBODY = "!nobody"
    MAX_TURNS = 20_000  # 計算量の上限
    STEPS = 300
    L2_GRID = (1e-4, 1e-3, 1e-2, 1e-1)

    def __init__(self):
        self.weights: dict[str, float] = {}

    @staticmethod
    def find_names(text: str, names: dict[str, str]) -> list[tuple[str, str, str, str]]:
        """[(人, 直前の文字, 直後の文字, 表記)]。names は {本文中の表記: 人}。長い表記を優先する。"""
        if not names:
            return []
        pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        return [
            (names[m.group()], text[max(0, m.start() - 1) : m.start()] or "^", text[m.end() : m.end() + 1] or "$", m.group())
            for m in re.finditer(pattern, text)
        ]

    def _candidates(self, text, speaker, history, names, reply_score) -> dict[str, dict[str, float]]:
        """{候補: {手がかり: 値}}。history は (本文, 話者) の新しい順。"""
        result: dict[str, dict[str, float]] = {self.NOBODY: {"nobody": 1.0}}

        def features(person):
            if person not in result:
                result[person] = {"me": 1.0} if person == self.ME else {"other": 1.0}
            return result[person]

        rank = 0
        for old_text, person in history:
            if person == speaker or person in result:
                continue
            row = features(person)
            row[f"rank:{rank}"] = 1.0
            if reply_score:
                row["fit"] = reply_score(old_text, text)
            rank += 1
        for person, before, after, surface in self.find_names(text, names):
            if person == speaker:
                continue
            row = features(person)
            for key in ("named", f"before:{before}", f"after:{after}", f"name:{surface}"):
                row[key] = row.get(key, 0.0) + 1.0
        return result

    def fit(self, turns: Sequence, names: dict[str, str], reply_score=None) -> None:
        """turns は (本文, 話者, 記録された宛先)。None は会話の切れ目。reply_score(前, 今, 位置)。"""
        self.weights = {}
        if np is None:
            return
        turns = turns[-self.MAX_TURNS :]
        examples = []  # (候補の手がかり, 正解の候補)
        history: list[tuple[str, str]] = []
        for i, current in enumerate(turns):
            if current is None:
                history = []
                continue
            text, speaker, answer = current
            if answer is None:
                for later in turns[i + 1 :]:
                    if later is None:
                        break
                    if later[1] != speaker:
                        answer = later[1]
                        break
            if answer is not None:
                scorer = (lambda old, new: reply_score(old, new, i)) if reply_score else None
                candidates = self._candidates(text, speaker, history, names, scorer)
                if len(candidates) > 1:
                    examples.append((candidates, answer if answer in candidates else self.NOBODY))
            history = [(text, speaker), *history][: LOG_LIMIT - 1]
        if len(examples) < 2:
            return

        keys: dict[str, int] = {}
        rows, cols, values, starts, answers, groups = [], [], [], [], [], []
        count = 0
        for n, (candidates, answer) in enumerate(examples):
            starts.append(count)
            for person, feats in candidates.items():
                if person == answer:
                    answers.append(count)
                for key, value in feats.items():
                    rows.append(count)
                    cols.append(keys.setdefault(key, len(keys)))
                    values.append(value)
                groups.append(n)
                count += 1
        x = coo_matrix((values, (rows, cols)), shape=(count, len(keys))).tocsr()
        starts, answers, groups = np.array(starts), np.array(answers), np.array(groups)
        target = np.zeros(count)
        target[answers] = 1.0

        def probabilities(w):
            z = x @ w
            z = np.exp(z - np.maximum.reduceat(z, starts)[groups])
            return z / np.add.reduceat(z, starts)[groups]

        def train(use, l2):  # use: 学習に使う発言かどうか。Adamで最適化
            w, m, v = np.zeros(len(keys)), np.zeros(len(keys)), np.zeros(len(keys))
            mask = use[groups]
            for step in range(1, self.STEPS + 1):
                gradient = x.T @ ((probabilities(w) - target) * mask) / use.sum() + l2 * w
                m = 0.9 * m + 0.1 * gradient
                v = 0.999 * v + 0.001 * gradient**2
                w -= 0.1 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
            return w

        valid = np.arange(len(examples)) % 5 == 4
        l2 = self.L2_GRID[-1]
        if valid.any():
            def loss(strength):
                p = probabilities(train(~valid, strength))[answers][valid]
                return -float(np.log(p + 1e-12).mean())

            l2 = min(self.L2_GRID, key=loss)
        w = train(np.ones(len(examples), dtype=bool), l2)
        self.weights = {key: float(w[i]) for key, i in keys.items()}

    def estimate(self, text, speaker, history, names, reply_score=None) -> Address:
        if not self.weights:
            return Address(speaker, None, 0.0, "unknown")
        candidates = self._candidates(text, speaker, history, names, reply_score)
        scores = {
            person: sum(self.weights.get(k, 0.0) * v for k, v in feats.items())
            for person, feats in candidates.items()
        }
        top = max(scores.values())
        total = sum(math.exp(v - top) for v in scores.values())
        person = max(scores, key=scores.get)  # 一番確率の高い候補をそのまま選ぶ (閾値なし)
        return Address(speaker, None if person == self.NOBODY else person, math.exp(scores[person] - top) / total, "learned")


# ---------------------------------------------------------------------------
# 単語置き換えエンジン
# ---------------------------------------------------------------------------
class ContextualWordReplacer:
    """文脈を考慮したトークンベースの単語置換エンジン"""

    # 置換ルールとして採用する大きさの範囲。
    # 文全体が丸ごと入れ替わるような差分や、1文字だけの差分 (「は」→「が」など)
    # をルールにすると、無関係な箇所まで書き換えてしまうので捨てる。
    MIN_RULE_CHARS = 2
    MAX_RULE_CHARS = 16
    MAX_RULE_TOKENS = 4

    def __init__(self, semantic_learner, char_sim=0.85, sem_sim=0.75, protected_words=None, commonness_func=None, end_ratio_func=None):
        self.semantic_learner = semantic_learner
        self.char_sim = char_sim
        self.sem_sim = sem_sim
        # 名前など。これらは完全一致のときしか置換しない (「花子」と「次郎」は
        # 文脈が似ているので、意味ベクトルの類似度で曖昧一致させると取り違える)
        self.protected_words = protected_words if protected_words is not None else set()
        # 文字列 -> 「その文字列を含む発言の割合」(記憶内の出現頻度)。None なら頻度による判断はしない
        self.commonness_func = commonness_func
        # 文字 -> 「その出現のうち発言の末尾にある割合」。None なら区切りの判断はしない
        self.end_ratio_func = end_ratio_func
        self._rule_cache: dict[tuple, list[dict]] = {}

    MIN_ANCHOR_CHARS = 2  # 差分の前後で、これ以上続く共通部分だけを「変わっていない部分」とみなす
    # 差分と差分の「間」にある共通部分は、これ以上長いときだけ「変わっていない部分」とみなす。
    # 短い共通部分は偶然の一致のことが多い (Pyth-on と Comm-on の "on" など)。そこで語を切ると
    # 「Pyth→Comm」のような切れ端のルールになるので、間の共通部分ごとひとまとまりの置換にする
    # (ルールは長くなるが、より限定的になるだけで壊れない)
    MIN_INTERIOR_ANCHOR_CHARS = 3
    RULE_CACHE_SIZE = 4096
    # --- 文脈の重視 ---
    # 置換ルールは、元の発言で「その語の前後にどんな文字が並んでいたか」(文字単位) を覚える。
    # 語が完全一致しても、記憶内でありふれた語は、周辺の文字も一致するときだけ置換する。
    # (「そんなにわからない」の「そんなに」だけを取り出したルールが、無関係な文の「そんなに」まで書き換えるのを防ぐ)
    # 稀な語 (「Python」「C++」など話題の語) は、入力の語を返信に差し替える本来の使い方では
    # 周辺が必ず違うので、周辺が違っても置換してよい。
    CONTEXT_WINDOW_CHARS = 12  # ルールに保存する、語の前後それぞれの文字数
    RARE_WORD_RATIO = 0.01  # この割合未満の発言にしか出ない文字列を「稀な語」とみなす
    EXACT_MIN_CONTEXT_CHARS = 2  # 稀でない語が完全一致したとき、語に隣接して一致している必要がある文字数 (前後の合計)
    FUZZY_MIN_CONTEXT_CHARS = 4  # 類似語 (あいまい一致) のとき、同上
    FORCED_SPLIT_COMMON_RATIO = 0.02  # 1文字の語をルールにしてよいかの判断に使う「ありふれている」の閾値

    def _is_common(self, text: str) -> bool:
        """記憶の中でありふれている文字列か。頻度が分からないときは False"""
        ratio = self._doc_ratio(text)
        return ratio is not None and ratio >= self.FORCED_SPLIT_COMMON_RATIO

    def _is_rare(self, text: str) -> bool:
        """記憶の中で稀な文字列か。頻度が分からないときは稀とは言えない (安全側＝文脈を要求する)"""
        ratio = self._doc_ratio(text)
        return ratio is not None and ratio < self.RARE_WORD_RATIO

    def _doc_ratio(self, text: str) -> float | None:
        """text を含む発言の割合。分からないときは None (0.0 は「一度も出ない」の意味)"""
        return None if self.commonness_func is None else self.commonness_func(text)

    def _is_usable_rule(self, old_tokens: list[str], new_tokens: list[str]) -> bool:
        """文字種に依存せず、誤適用しにくい置換ルールだけを採用する。"""
        if not old_tokens or not new_tokens:
            return False

        old_text = "".join(old_tokens)
        new_text = "".join(new_tokens)
        if not new_text or old_text == new_text:
            return False

        # 複数の1文字トークンからなる断片は、語として認識されていない可能性が高い。
        if len(old_tokens) > 1 and all(len(token) == 1 for token in old_tokens):
            return False

        # 短い文字列は誤一致しやすい。登録語、または記憶内で十分に稀な語だけ許可する。
        # 文字種ではなく、実際のコーパス頻度で判断する。頻度情報が無ければ安全側に倒す。
        if len(old_text) < self.MIN_RULE_CHARS and old_text not in self.protected_words:
            if self._doc_ratio(old_text) is None or self._is_common(old_text):
                return False

        if len(old_tokens) > self.MAX_RULE_TOKENS or len(new_tokens) > self.MAX_RULE_TOKENS:
            return False
        return max(len(old_text), len(new_text)) <= self.MAX_RULE_CHARS

    def _core_pairs(self, old: str, new: str) -> list[tuple[str, str, bool, int]]:
        """入れ替わった部分だけを [(旧, 新, 全体が入れ替わったか, 旧での開始位置)] で取り出す。

        トークンの切れ目が文ごとにずれると、「猫ばかり」→「水泳ばかり」や
        「寿司が好きですよ」→「茶道が好きです」のように、助詞や文末ごと
        入れ替わった形で差分が出る。文字単位で比べ、2文字以上続く共通部分を
        「変わっていない部分」として除くと、「猫」→「水泳」「寿司」→「茶道」が取れる。
        1文字だけの共通部分 (「電車」→「電話」の「電」など) は語の一部なので除かない。
        """
        anchor = self.MIN_ANCHOR_CHARS
        spans: list[list[int]] = []  # [旧の開始, 旧の終了, 新の開始, 新の終了]
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
            if tag == "equal":
                continue
            if spans and i1 - spans[-1][1] < self.MIN_INTERIOR_ANCHOR_CHARS:  # 間の共通部分が短い → 同じ差分として繋ぐ
                spans[-1][1], spans[-1][3] = i2, j2
            else:
                spans.append([i1, i2, j1, j2])
        if not spans:
            return []

        first, last = spans[0], spans[-1]
        if 0 < first[0] < anchor and first[0] == first[2]:  # 先頭の短い共通部分も取り込む
            first[0] = first[2] = 0
        tail_old, tail_new = len(old) - last[1], len(new) - last[3]
        if 0 < tail_old < anchor and tail_old == tail_new:  # 末尾の短い共通部分も取り込む
            last[1], last[3] = len(old), len(new)

        return [
            (old[i1:i2], new[j1:j2], i1 == 0 and i2 == len(old) and j1 == 0 and j2 == len(new), i1)
            for i1, i2, j1, j2 in spans
        ]

    def extract_token_replacements(self, before_tokens: list[str], after_tokens: list[str]) -> list[dict]:
        """置換ルールを抽出する。履歴はほぼ毎回同じ内容なので結果を使い回す。"""
        # 登録語の「個数」ではなく内容をキーにする。同数の名前を入れ替えた場合も安全。
        key = (tuple(before_tokens), tuple(after_tokens), frozenset(self.protected_words))
        rules = self._rule_cache.get(key)
        if rules is None:
            if len(self._rule_cache) >= self.RULE_CACHE_SIZE:
                self._rule_cache.clear()
            rules = self._rule_cache[key] = self._extract_token_replacements(before_tokens, after_tokens)
        return rules

    def _extract_token_replacements(self, before_tokens: list[str], after_tokens: list[str]) -> list[dict]:
        """置換ペアと、その前後の文脈 (文字単位) を抽出する。

        文脈はトークン列ではなく元の文の文字列から切り出す。トークンの切れ目は文ごとにずれるので、
        文字で持った方が照合が安定する。「そんなにわから→意味わから」のように語の一部だけを
        芯として取り出すときも、芯の直後に「わから」が続いていた、という事実を文脈に含める。
        """
        replacements = []
        window = self.CONTEXT_WINDOW_CHARS
        before_text = "".join(before_tokens)
        matcher = difflib.SequenceMatcher(None, before_tokens, after_tokens)

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != 'replace':
                continue
            old_tokens = before_tokens[i1:i2]
            new_tokens = after_tokens[j1:j2]

            # 1文字トークンが並んだだけの断片 (「C++」→ C,+,+ / 「CommonLisp」→ C,o,m,m,on,L,i,s,p) は、
            # 差が出た部分だけ切り出すと語として成り立たない切れ端になる。
            # 隣り合う同じ1文字トークンまで含めて、ひとかたまりの語として扱う。
            fragment_run = len(old_tokens) >= 2 and all(len(tok) == 1 for tok in old_tokens)
            if fragment_run:
                while i1 > 0 and j1 > 0 and len(before_tokens[i1 - 1]) == 1 and before_tokens[i1 - 1] == after_tokens[j1 - 1]:
                    i1 -= 1
                    j1 -= 1
                while i2 < len(before_tokens) and j2 < len(after_tokens) and len(before_tokens[i2]) == 1 and before_tokens[i2] == after_tokens[j2]:
                    i2 += 1
                    j2 += 1
                old_tokens = ["".join(before_tokens[i1:i2])]
                new_tokens = ["".join(after_tokens[j1:j2])]

            span_start = len("".join(before_tokens[:i1]))  # 差分の範囲が元の文の何文字目から始まるか
            span_text = "".join(before_tokens[i1:i2])

            core_pairs = (
                [(old_tokens[0], new_tokens[0], True, 0)]  # 断片の並びは、すでに語の単位にしてある
                if fragment_run
                else self._core_pairs("".join(old_tokens), "".join(new_tokens))
            )
            for old_core, new_core, whole, offset in core_pairs:
                # 名前 (登録語) の入れ替えは、文字単位の差分で切らず必ず丸ごと1語として扱う
                named = "".join(old_tokens) in self.protected_words or "".join(new_tokens) in self.protected_words
                if whole or named:
                    rule_old, rule_new, offset = old_tokens, new_tokens, 0
                    core_text = span_text
                else:
                    rule_old, rule_new = [old_core], [new_core]
                    core_text = old_core
                # 置換先は出力の連結にしか使わない (マッチングに使うのは置換元だけ) ので、1つの文字列にまとめる。
                rule_new = ["".join(rule_new)]
                if not self._is_usable_rule(rule_old, rule_new):
                    continue
                whole_sentence = bool(whole or named) and i1 == 0 and i2 == len(before_tokens)
                # 文の一部を差し替えるルールは「語」に限る。句読点や記号を含むものは文末や節なので、
                # 適用すると返信の言い回しそのものが別の文に化ける (「見せて～？」→「みたいの？」など)
                if not whole_sentence and not named and (
                    self._crosses_phrase("".join(rule_old)) or self._crosses_phrase(rule_new[0])
                ):
                    continue
                start = span_start + offset
                end = start + len(core_text)
                replacements.append({
                    "old": rule_old,
                    "new": rule_new,
                    "left_text": before_text[max(0, start - window):start],
                    "right_text": before_text[end:end + window],
                    # 発言まるごとの入れ替えか。一部を取り出しただけのルールは「文全体」ではない
                    "whole_sentence": whole_sentence,
                })
        return replacements

    BOUNDARY_END_RATIO = 0.5  # 出現のうちこの割合以上が発言の末尾にある文字は、区切りとみなす

    def _crosses_phrase(self, text: str) -> bool:
        """区切りとして学習した文字を含むか。何が区切りかは記憶から決める。登録語 (名前) は除く。"""
        if self.end_ratio_func is None or text in self.protected_words:
            return False
        return any(self.end_ratio_func(c) >= self.BOUNDARY_END_RATIO for c in set(text))

    @staticmethod
    def _adjacent_match(actual: str, expected: str, from_end: bool) -> int:
        """語に隣接する側から数えて、何文字連続で一致しているか。

        from_end=True は左側の文脈 (末尾が語に隣接)、False は右側の文脈 (先頭が語に隣接)。
        """
        n = 0
        limit = min(len(actual), len(expected))
        while n < limit:
            if from_end:
                same = actual[len(actual) - 1 - n] == expected[len(expected) - 1 - n]
            else:
                same = actual[n] == expected[n]
            if not same:
                break
            n += 1
        return n

    def _context_chars(self, tokens: list[str], idx: int, length: int, rep: dict) -> int:
        """語の直前・直後の文字が、ルールを作った元の文とどれだけ一致するか (前後の合計文字数)"""
        window = self.CONTEXT_WINDOW_CHARS
        left = "".join(tokens[max(0, idx - window):idx])[-window:]
        right = "".join(tokens[idx + length: idx + length + window])[:window]
        return (
            self._adjacent_match(left, rep.get("left_text", ""), from_end=True)
            + self._adjacent_match(right, rep.get("right_text", ""), from_end=False)
        )

    def _match_context_and_semantics(
        self, tokens: list[str], idx: int, rep: dict, natural: set[str] | None = None
    ) -> bool:
        """語が一致 (または類似) し、かつ周辺の文脈が十分一致しているかを判定する。

        - 発言まるごとの入れ替えルール : 文全体が一致するときだけ
        - 名前 (登録語)                : 完全一致なら常に置換
        - 稀な語が完全一致              : 周辺が違っても置換 (話題の語を差し替える本来の使い方)
        - ありふれた語が完全一致        : 語に隣接する文字が EXACT_MIN_CONTEXT_CHARS 以上一致
        - 類似語 (あいまい一致)         : 語に隣接する文字が FUZZY_MIN_CONTEXT_CHARS 以上一致
        """
        old_tokens = rep["old"]
        if idx + len(old_tokens) > len(tokens):
            return False

        is_exact_match = (tokens[idx: idx + len(old_tokens)] == old_tokens)
        if not is_exact_match:
            for offset, old_w in enumerate(old_tokens):
                target_w = tokens[idx + offset]
                if old_w in self.protected_words or target_w in self.protected_words:
                    return False
                if Levenshtein.normalized_similarity(target_w, old_w) >= self.char_sim:
                    continue
                if self.semantic_learner.calculate_similarity(target_w, old_w) >= self.sem_sim:
                    continue
                return False

        has_other_text = len(tokens) > len(old_tokens)
        is_name_rule = any(tok in self.protected_words for tok in old_tokens)

        # 文全体が入れ替わった履歴から作ったルールは、文全体にだけ適用する
        # (でないと「った→ぃ」のようなルールが、あらゆる文の一部を壊す)。話者名・自分の名前は例外
        if rep.get("whole_sentence") and not is_name_rule:
            return is_exact_match and not has_other_text
        if is_name_rule and is_exact_match:
            return True

        context = self._context_chars(tokens, idx, len(old_tokens), rep)
        if is_exact_match:
            if self._is_rare("".join(old_tokens)):
                return True
            return context >= self.EXACT_MIN_CONTEXT_CHARS
        return context >= self.FUZZY_MIN_CONTEXT_CHARS

    def execute_replace(
        self,
        text: str,
        after_list: list[str],
        before_list: list[str],
        tokenizer_func,
        *,
        self_names: Iterable[str] = (),
        base_speaker: str | None = None,
    ) -> str:
        """文脈付き置換を実行する

        self_names / base_speaker を渡すと、「誰かの名前 → 自分の名前」のルールは
        その人自身の発言 (base_speaker) にだけ適用する。これは「自分の発言の中の自分の名前」を
        直すためのルールなので、別の人の発言の中でその名前が出てきても (呼びかけ・他人の話) 自分の名前には直さない。
        base_speaker が None なら制限しない。

        [ME] / [YOU] などのプレースホルダーは最後に別処理で置換するので、ここでは絶対に触らない。
        """
        # すべての置換履歴からトークンベースのルールを構築
        all_rules = []
        for after, before in zip(after_list, before_list):
            if not after or not before:
                continue
            b_tokens = tokenizer_func(before, drop_threshold=0.4, extra_words=PLACEHOLDERS)
            a_tokens = tokenizer_func(after, drop_threshold=0.4, extra_words=PLACEHOLDERS)
            all_rules.extend(self.extract_token_replacements(b_tokens, a_tokens))

        # 仮の呼び名が絡むルールは捨てる (過去に保存された履歴の分もここで無効になる)
        all_rules = [
            r for r in all_rules
            if DEFAULT_USER not in ("".join(r["old"]), "".join(r["new"]))
        ]

        # プレースホルダーを置換元・置換先に含むルールは捨てる
        all_rules = [
            r for r in all_rules
            if not any(p in "".join(r["old"]) or p in "".join(r["new"]) for p in PLACEHOLDERS)
        ]

        if base_speaker is not None:
            mine = set(self_names)
            all_rules = [
                r for r in all_rules
                if not (
                    "".join(r["new"]) in mine
                    and "".join(r["old"]) in self.protected_words
                    and "".join(r["old"]) != base_speaker
                )
            ]

        # 最新の履歴を優先
        all_rules.reverse()
        self.last_applied: list[tuple[str, str]] = []  # この呼び出しで入れ替えた (元の語, 新しい語)

        # 入力文をトークナイズ。置換したい語は、助詞などとくっついていても
        # 単独のトークンとして切り出す (でないとルールと照合できない)。
        # プレースホルダーも必ず単独の1トークンにする
        targets = {rule["old"][0] for rule in all_rules if len(rule["old"]) == 1} | PLACEHOLDERS
        tokens = tokenizer_func(text, drop_threshold=0.4, extra_words=targets)
        i = 0
        while i < len(tokens):
            if tokens[i] in PLACEHOLDERS:  # 絶対に触らない
                i += 1
                continue
            replaced = False
            for rule in all_rules:
                span = tokens[i:i + len(rule["old"])]
                if any(t in PLACEHOLDERS for t in span):  # ルールがプレースホルダーをまたぐ場合も除外
                    continue
                if self._match_context_and_semantics(tokens, i, rule):
                    logger.info(f"文脈置換適用: {tokens[i:i+len(rule['old'])]} -> {rule['new']} (文脈: {rule['left_text']}_{rule['right_text']})")
                    self.last_applied.append(("".join(tokens[i:i + len(rule["old"])]), "".join(rule["new"])))
                    # トークンリストを書き換え
                    tokens[i:i+len(rule['old'])] = rule['new']
                    i += len(rule['new'])
                    replaced = True
                    break
            if not replaced:
                i += 1

        return "".join(tokens)


@dataclass(slots=True)
class _ChunkBeam:
    chunks: tuple[str, ...]
    logprob: float
    relevance: float = 0.0
    finished: bool = False
    reference: str = ""  # この経路の出発点になった参考返信


class ChunkComposer:
    """会話記憶のチャンク遷移を使う、小規模な条件付きBeam Search生成器。

    roleラベルは人手で付けず、同一発言内の左右文脈と遷移統計に任せる。
    初期版では既存NgramTokenizerの分割結果をチャンクとして扱う。
    """

    EOS = "<EOS>"
    BOS = "<BOS>"

    def __init__(self, tokenizer, semantic_space=None, beam_width=5,
                 max_chunks=20, max_candidates=100, max_seed_replies=8):
        self.tokenizer = tokenizer
        self.semantic_space = semantic_space
        self.beam_width = max(1, int(beam_width))
        self.max_chunks = max(2, int(max_chunks))
        self.max_candidates = max(10, int(max_candidates))
        self.max_seed_replies = max(1, int(max_seed_replies))
        self.transitions: dict[str, Counter] = {}
        self.starts: Counter = Counter()
        self.trigrams: set[tuple[str, str, str]] = set()  # 記憶に実際にある3区切りの並び (文頭・文末を含む)
        self.chunk_counts: Counter = Counter()
        # roleを固定ラベルで付けず、左右の出現文脈を潜在的な機能表現として保持する。
        self.left_context: dict[str, Counter] = {}
        self.right_context: dict[str, Counter] = {}
        self.ready = False
        self._trained_size = -1
        self.last_reference = ""  # 直近の合成で基準にした参考返信

    def tokenize(self, text: str) -> list[str]:
        # 意味語の境界は tokenize_words に任せ、間にある句読点・空白は
        # 元の文字列から回収する。これにより出力時に表記を失わない。
        words = self.tokenizer.tokenize_words(text, cohesion_threshold=0.4)
        if not words:
            return [text] if text else []
        chunks: list[str] = []
        cursor = 0
        for word in words:
            pos = text.find(word, cursor)
            if pos < 0:
                # tokenizer側の正規化等で位置を復元できない場合は安全に全体を1単位にする。
                return [text]
            if pos > cursor:
                chunks.append(text[cursor:pos])
            chunks.append(word)
            cursor = pos + len(word)
        if cursor < len(text):
            chunks.append(text[cursor:])
        return [c for c in chunks if c]

    def train(self, entries: Sequence, *, max_entries: int = 100_000) -> None:
        transitions: dict[str, Counter] = {}
        starts: Counter = Counter()
        counts: Counter = Counter()
        left_context: dict[str, Counter] = {}
        right_context: dict[str, Counter] = {}
        self.trigrams = set()
        # 末尾の記憶を使う。発言をまたいだ遷移は絶対に学習しない。
        usable = entries[-max_entries:]
        for entry in usable:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            text, speaker = entry[0], str(entry[1])
            if not _is_composer_source((text, speaker)):
                continue
            chunks = self.tokenize(text)
            if not chunks:
                continue
            starts[chunks[0]] += 1
            self._add_trigrams(chunks)
            counts.update(chunks)
            for i, chunk in enumerate(chunks):
                left = chunks[i - 1] if i else self.BOS
                right = chunks[i + 1] if i + 1 < len(chunks) else self.EOS
                left_context.setdefault(chunk, Counter())[left] += 1
                right_context.setdefault(chunk, Counter())[right] += 1
            for left, right in zip(chunks, chunks[1:]):
                transitions.setdefault(left, Counter())[right] += 1
            transitions.setdefault(chunks[-1], Counter())[self.EOS] += 1
        self.transitions = transitions
        self.starts = starts
        self.chunk_counts = counts
        self.left_context = left_context
        self.right_context = right_context
        self.ready = bool(starts and transitions)
        self._trained_size = len(entries)

    def _add_trigrams(self, chunks: list[str]) -> None:
        seq = [self.BOS, *chunks, self.EOS]
        self.trigrams.update(zip(seq, seq[1:], seq[2:]))

    def observe(self, text: str) -> None:
        """学習済みモデルへ新しいボット発言を増分追加する。"""
        chunks = self.tokenize(text)
        if not chunks:
            return
        self.starts[chunks[0]] += 1
        self._add_trigrams(chunks)
        self.chunk_counts.update(chunks)
        for i, chunk in enumerate(chunks):
            left = chunks[i - 1] if i else self.BOS
            right = chunks[i + 1] if i + 1 < len(chunks) else self.EOS
            self.left_context.setdefault(chunk, Counter())[left] += 1
            self.right_context.setdefault(chunk, Counter())[right] += 1
        for left, right in zip(chunks, chunks[1:]):
            self.transitions.setdefault(left, Counter())[right] += 1
        self.transitions.setdefault(chunks[-1], Counter())[self.EOS] += 1
        self.ready = True
        self._trained_size += 1

    def _transition_logprob(self, left: str, right: str) -> float:
        row = self.transitions.get(left)
        if not row:
            return -12.0
        # Add-one smoothing over the observed outgoing candidates.
        total = sum(row.values())
        return math.log((row.get(right, 0) + 0.15) / (total + 0.15 * (len(row) + 1)))

    def _relevance(self, text: str, query_vector=None) -> float:
        if self.semantic_space is None or query_vector is None:
            return 0.0
        vec = self.semantic_space.embed_text(text)
        if vec is None:
            return 0.0
        try:
            return max(-1.0, min(1.0, float(vec @ query_vector)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _lexical_relevance(text: str, query: str) -> float:
        """文字n-gramの重なり。意味ベクトルが弱い短文でも話題性を残す。"""
        q = set(tokenize_ngrams(query))
        t = set(tokenize_ngrams(text))
        if not q or not t:
            return 0.0
        # 入力側を基準にした適合率。長い返答が有利になりすぎない。
        return len(q & t) / len(q)

    @staticmethod
    def _is_punctuation(chunk: str) -> bool:
        return bool(chunk) and all(unicodedata.category(c).startswith(('P', 'Z')) for c in chunk)

    def compose(
        self,
        query: str,
        reply_seeds: Sequence[tuple[str, float]],
        *,
        avoid: Sequence[str] = (),
        reference_weight: float = 0.6,
        reference_min: float = 0.45,
    ) -> str | None:
        """入力条件付きBeam Search。

        返信候補の冒頭2チャンクを固定する旧方式をやめ、候補は「開始チャンク」の
        手掛かりとしてだけ使う。以降は入力との関連性・遷移確率・重複ペナルティを
        各ステップで評価する。
        """
        self.last_reference = ""
        if not self.ready or not reply_seeds:
            return None

        query_vector = (
            self.semantic_space.embed_text(query)
            if self.semantic_space is not None and getattr(self.semantic_space, "ready", False)
            else None
        )
        # 同じ開始語ばかりにならないよう、候補返信を重複排除して開始点を分散。
        seed_scores: dict[str, float] = {}
        seed_texts: dict[str, str] = {}
        for reply, raw_score in reply_seeds:
            chunks = self.tokenize(reply)
            if not chunks:
                continue
            first = chunks[0]
            score = max(0.0, min(1.0, float(raw_score)))
            if first not in seed_scores or score > seed_scores[first]:
                seed_scores[first] = score
                seed_texts[first] = reply
        if not seed_scores:
            return None

        # 低スコア候補も一定数残し、毎回同じ一つの開始点に固定されるのを防ぐ。
        starts = sorted(seed_scores, key=seed_scores.get, reverse=True)[:max(self.max_seed_replies, 12)]
        beams: list[_ChunkBeam] = []
        for first in starts:
            seed_bonus = 0.20 * math.log(max(1e-4, seed_scores[first]))
            rel = self._relevance(first, query_vector)
            lex = self._lexical_relevance(first, query)
            beams.append(_ChunkBeam(
                (first,), seed_bonus + 0.55 * rel + 0.25 * lex, rel, reference=seed_texts[first]
            ))

        avoid_norm = [unicodedata.normalize('NFKC', a or '').strip() for a in avoid if a]
        completed: list[_ChunkBeam] = []
        for _ in range(self.max_chunks):
            expanded: list[_ChunkBeam] = []
            for beam in beams:
                last = beam.chunks[-1]
                row = self.transitions.get(last, Counter())
                if not row:
                    continue
                choices = row.most_common(self.max_candidates)
                for nxt, _count in choices:
                    # 直前の2区切りからのつながりが、記憶に実際にあるものだけを許す (文法の崩れを防ぐ)
                    before = beam.chunks[-2] if len(beam.chunks) >= 2 else self.BOS
                    if (before, last, nxt) not in self.trigrams:
                        continue
                    if nxt == self.EOS:
                        text = ''.join(beam.chunks).strip()
                        if len(beam.chunks) >= 2 and len(text) >= 4:
                            completed.append(_ChunkBeam(beam.chunks, beam.logprob + self._transition_logprob(last, nxt), beam.relevance, True, beam.reference))
                        continue
                    if len(beam.chunks) >= 2 and nxt == beam.chunks[-1] == beam.chunks[-2]:
                        continue
                    # 既出の同一チャンクを連発する経路を抑える (句読点は除外)。
                    if not self._is_punctuation(nxt) and beam.chunks.count(nxt) >= 2:
                        continue
                    seq = beam.chunks + (nxt,)
                    # 直近2〜5チャンクの並びが既出なら、その句を丸ごと再生成する経路を拒否。
                    repeated_phrase = False
                    for width in range(2, min(5, len(seq) // 2 + 1) + 1):
                        tail = seq[-width:]
                        phrase = ''.join(tail)
                        if len(phrase.strip()) < 5:
                            continue
                        for start in range(0, len(seq) - 2 * width + 1):
                            if tuple(seq[start:start + width]) == tuple(tail):
                                repeated_phrase = True
                                break
                        if repeated_phrase:
                            break
                    if repeated_phrase:
                        continue
                    text = ''.join(seq)
                    semantic = self._relevance(text, query_vector)
                    lexical = self._lexical_relevance(text, query)
                    # 入力との適合度を毎回評価。遷移確率だけで人気定型文に流れるのを防ぐ。
                    step_score = (
                        self._transition_logprob(last, nxt)
                        + 0.90 * semantic
                        + 0.42 * lexical
                        # 参考返信の意味から離れていく経路は順位を下げる
                        + reference_weight * self._reference_fit(text, beam.reference)
                    )
                    # 過去の直近返答と同一・酷似する経路にペナルティ。
                    normalized = unicodedata.normalize('NFKC', text).strip()
                    if any(normalized == old for old in avoid_norm):
                        step_score -= 2.5
                    elif any(len(normalized) > 4 and len(old) > 4 and
                             Levenshtein.normalized_similarity(normalized, old) >= 0.82
                             for old in avoid_norm):
                        step_score -= 1.25
                    expanded.append(_ChunkBeam(
                        seq, beam.logprob + step_score, semantic, False, beam.reference
                    ))

            if not expanded:
                break

            # 同じ文面・同じ末尾に探索枠を独占させない。上位候補を多様性込みで選ぶ。
            expanded.sort(
                key=lambda item: (
                    item.logprob / (max(1, len(item.chunks)) ** 0.72)
                    + 0.25 * item.relevance
                ),
                reverse=True,
            )
            selected: list[_ChunkBeam] = []
            seen_text: set[str] = set()
            seen_last: Counter = Counter()
            for item in expanded:
                text = ''.join(item.chunks)
                if text in seen_text or seen_last[item.chunks[-1]] >= 2:
                    continue
                selected.append(item)
                seen_text.add(text)
                seen_last[item.chunks[-1]] += 1
                if len(selected) >= self.beam_width:
                    break
            beams = selected
            if not beams:
                break

        # 完成した文は、参考返信から離れすぎていたら捨てる (途中の文は短いので、足切りは完成時だけ)
        if self.semantic_space is not None and self.semantic_space.ready:
            completed = [
                item for item in completed
                if self._reference_fit(''.join(item.chunks).strip(), item.reference) >= reference_min
            ]
        if not completed:
            return None

        def final_rank(item: _ChunkBeam) -> float:
            text = ''.join(item.chunks).strip()
            score = item.logprob / (max(1, len(item.chunks)) ** 0.72)
            score += 0.35 * self._relevance(text, query_vector)
            score += 0.18 * self._lexical_relevance(text, query)
            score += 0.35 * self._reference_fit(text, item.reference)
            normalized = unicodedata.normalize('NFKC', text)
            for old in avoid_norm:
                if normalized == old:
                    score -= 3.0
                elif len(normalized) > 4 and len(old) > 4:
                    score -= 1.5 * Levenshtein.normalized_similarity(normalized, old)
            return score

        # 上位数件から確率的に選ぶ。常に最頻の定型文を返す挙動を緩和。
        ranked = sorted(completed, key=final_rank, reverse=True)
        unique: list[_ChunkBeam] = []
        seen: set[str] = set()
        for item in ranked:
            text = ''.join(item.chunks).strip()
            if text and text not in seen:
                unique.append(item)
                seen.add(text)
            if len(unique) >= 4:
                break
        if not unique:
            return None
        if len(unique) == 1:
            best = unique[0]
        else:
            scores = [final_rank(item) for item in unique]
            # 上位候補を中心に、差が小さいほど多様性を出す。
            top = scores[0]
            weights = [math.exp(max(-8.0, (score - top) * 1.8)) for score in scores]
            best = random.choices(unique, weights=weights, k=1)[0]

        result = ''.join(best.chunks).strip()
        if len(result) < 2 or result == query.strip():
            return None
        # 連続した長い部分文字列の完全重複を最終段階でも除外する。
        normalized_result = unicodedata.normalize('NFKC', result)
        for width in range(min(24, len(normalized_result) // 2), 4, -1):
            found = False
            for start in range(0, len(normalized_result) - 2 * width + 1):
                phrase = normalized_result[start:start + width]
                if phrase.strip() and normalized_result.find(phrase, start + width) >= 0:
                    found = True
                    break
            if found:
                return None
        if any(Levenshtein.normalized_similarity(result, old) >= 0.92 for old in avoid_norm if old):
            # 似た返答しか生成できないなら、無理に新文を捏造せず従来検索へ戻す。
            return None
        self.last_reference = best.reference
        return result

    def _reference_fit(self, text: str, reference: str) -> float:
        """生成中の文と参考返信の意味の近さ。意味ベクトルが使えなければ0。"""
        if self.semantic_space is None or not self.semantic_space.ready:
            return 0.0
        return self._relevance(text, self.semantic_space.embed_text(reference))

# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------
class Himawaria:
    """会話記憶の検索・学習・応答を管理するクラス。"""

    def __init__(
        self,
        directory: str,
        maximum_word_replacer_memory: int = 128,
        min_similarity_threshold: float = 0.45,  # 互換性のため保持 (現在は未使用)
        *,
        config: SearchConfig | None = None,
        max_sentences: int = MAX_SENTENCES,
        autosave_every: int = 1,
        semantic_rebuild_interval: int = 50,
        rng: random.Random | None = None,
    ):
        self.direc = Path(directory)
        self.direc.mkdir(parents=True, exist_ok=True)

        self.maximum_word_replacer_memory = maximum_word_replacer_memory
        self.min_similarity_threshold = min_similarity_threshold
        self.config = config or SearchConfig()
        self.max_sentences = max_sentences
        self.autosave_every = max(1, autosave_every)
        self.semantic_rebuild_interval = semantic_rebuild_interval
        self._rng = rng or random.Random()

        self.memory: dict = {}
        self.settings: dict = {}
        self.chara_style = ""

        self.last_bot_response = ""
        self.last_bot_base = ""
        self.last_input_content = ""
        self.last_input_similar = ""
        self.last_bot_base_user = ""
        self.last_input_user = ""
        self.last_input_similar_user = ""
        self.pre_heart = 0
        self.heart = 0
        self.last_user = DEFAULT_USER
        self.last_user_replied = DEFAULT_USER
        self.current_voice: str | None = None
        self.user_log: list = [None] * 10
        self.word_replacer_memory_after: list[str] = []
        self.word_replacer_memory_before: list[str] = []
        self.last_previous_input_user = ""
        self.last_previous_input_content = ""
        self.rate = 1.0
        self.latest_log: list = [["init", "init"]]

        self.tokenizer = NgramTokenizer()
        self.semantic_learner = SemanticSpace()  # 名前は互換のため据え置き
        self.index = TfidfIndex(
            stop_df_ratio=self.config.stop_df_ratio,
            stop_token_weight=self.config.stop_token_weight,
            stop_min_docs=self.config.stop_min_docs,
        )
        self.dense = DenseIndex()
        self.translation = TranslationModel()
        self._translation_stamp: tuple[int, int] | None = None  # (学習時の記憶件数, 意味空間の版)
        self._reply_token_cache: dict[str, list[str]] = {}
        self._reusable_cache: dict[tuple[str, str], tuple[bool, int, int]] = {}
        self.learned_weights: list[float] | None = None  # train_reranker() で学習した重み
        self.addressee = AddresseeEstimator()
        self._addressee_stamp: tuple[int, int] | None = None
        self.last_address: Address | None = None  # 直近の入力の「誰が・誰に」
        self._role_me = AddresseeEstimator.ME  # 返事をする人。重みの学習中だけ、実際に返事をした人にする
        self._role_counts: dict[tuple, float] = {}
        self._role_stamp: tuple[int, int] | None = None
        self.silent_when_not_addressed = False  # True なら、他の人宛ての発言には返事をしない
        self.contextual_word_replacer = ContextualWordReplacer(
            semantic_learner=self.semantic_learner,
            protected_words=self.tokenizer.forced_words,
            commonness_func=self._string_doc_ratio,
            end_ratio_func=self._char_end_ratio,
        )
        self.chunk_composer = ChunkComposer(
            tokenizer=self.tokenizer,
            semantic_space=self.semantic_learner,
            beam_width=18,
            max_chunks=24,
            max_candidates=120,
            max_seed_replies=16,
        )
        self.chunk_generation_enabled = True  # 合成は別の文をつなげることがあるので、使うときだけ True にする
        # 入れ替えた語について学習した返信があるときの使い方。"replace": 返事の代わりにする / "append": 後ろに続ける / None: 使わない
        self.knowledge_mode: str | None = "replace"
        self._chunk_model_dirty = True
        self._commonness_cache: dict[str, float] = {}
        self._commonness_stamp = 0
        self._char_total: Counter = Counter()
        self._char_end: Counter = Counter()
        self._char_stamp = 0
        self._semantic_trained_size: int | None = None
        self._unsaved = 0
        self._main_is_valid = False

        self._load_initial_data()
        self._init_tokenizer()
        # 話者名・自分の名前は本文中でも必ず1語として切り出す (名前置換の前提)
        self._register_names(entry[1] for entry in self.memory["sentence"] if len(entry) >= 2)
        self._load_reranker()

        sentences = self.memory["sentence"]
        if sentences:
            self.heart = self._rng.randint(0, len(sentences) - 1)

    # ------------------------------------------------------------------
    # 読み込み・保存
    # ------------------------------------------------------------------
    @property
    def my_names(self) -> list[str]:
        return [n for n in self.settings.get("mynames", "").split("|") if n]

    def _my_name(self) -> str:
        """[ME] に入れる名前。settings に myname が無ければ mynames の先頭を使う。"""
        return self.settings.get("myname") or next(iter(self.my_names), "")

    def _load_initial_data(self):
        """設定・記憶・キャラクター口調ファイルの読み込み"""
        memory_path = self.direc / "memory.json"
        backup_path = self.direc / "memory_backup.json"
        settings_path = self.direc / "settings.json"
        chara_path = self.direc / "chara_style.txt"

        if settings_path.exists():
            with open(settings_path, "r", encoding="utf8") as f:
                self.settings = json.load(f)
        else:
            self.settings = {"mynames": "ひまわり|ヒマワリ"}

        self.memory = {}
        for path in (memory_path, backup_path):
            if not path.exists():
                continue
            try:
                with open(path, "r", encoding="utf8") as f:
                    data = json.load(f)
            except (OSError, ValueError) as e:
                logger.warning("記憶ファイルの読み込みに失敗: %s (%s)", path, e)
                continue
            if isinstance(data, dict) and "sentence" in data:
                self.memory = data
                self._main_is_valid = path == memory_path
                break
            logger.warning("記憶ファイルの形式が不正です: %s", path)

        if not self.memory and (memory_path.exists() or backup_path.exists()):
            raise RuntimeError(f"記憶ファイルを読めません。上書きを防ぐため停止します: {self.direc}")

        self.memory.setdefault("sentence", [])
        self.memory.setdefault("word_replacer_memory_after", [])
        self.memory.setdefault("word_replacer_memory_before", [])
        self.word_replacer_memory_after = self.memory["word_replacer_memory_after"]
        self.word_replacer_memory_before = self.memory["word_replacer_memory_before"]

        if chara_path.exists():
            self.chara_style = chara_path.read_text(encoding="utf8")
        else:
            self.chara_style = ""
            chara_path.write_text("", encoding="utf8")

    def _init_tokenizer(self):
        """保存済みモデルがあれば読み込み、なければ記憶から学習する"""
        candidates = (
            (self.direc / TOKENIZER_FILE, self.tokenizer.load),
            (self.direc / LEGACY_TOKENIZER_FILE, self.tokenizer.load_legacy_pickle),
        )
        for path, loader in candidates:
            if not path.exists():
                continue
            try:
                loader(path)
                return
            except Exception as e:  # 壊れたモデルは捨てて学習し直す
                logger.warning("トークナイザーモデルの読み込みに失敗しました: %s (%s)", path, e)
        self._train_tokenizer_from_memory()

    def _train_tokenizer_from_memory(self):
        self.tokenizer.train(
            entry[0]
            for entry in self.memory["sentence"]
            if len(entry) >= 2 and _is_trainable(entry[0], entry[1])
        )

    @staticmethod
    def _write_json_atomic(path: Path, data: dict, backup_path: Path | None = None):
        """一時ファイルに書いてから置き換える。旧ファイルはバックアップへ退避する。"""
        tmp_path = path.with_name(path.name + ".tmp")
        with open(tmp_path, "w", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, indent=4, sort_keys=True, separators=(',', ': '))
        if backup_path is not None and path.exists():
            os.replace(path, backup_path)
        os.replace(tmp_path, path)

    def save_data(self):
        """記憶とトークナイザーを保存する"""
        memory_path = self.direc / "memory.json"
        backup_path = self.direc / "memory_backup.json"
        # 本体が壊れている可能性がある間は、正常なバックアップを上書きしない
        self._write_json_atomic(
            memory_path, self.memory, backup_path if self._main_is_valid else None
        )
        self._main_is_valid = True
        self.tokenizer.save(self.direc / TOKENIZER_FILE)
        self._unsaved = 0

    # ------------------------------------------------------------------
    # 学習
    # ------------------------------------------------------------------
    def learn_sentence(self, x: str, u: str, save: bool = True, direct_learning: bool = False, to: str | None = None):
        """会話を記憶に追加する"""
        if u in self.my_names:
            speaker = "!output"
        elif direct_learning and u not in RESERVED_SPEAKERS:
            speaker = "!input-" + u
        else:
            speaker = u
        if direct_learning and self.last_previous_input_user != "":
            x = x.replace(self.last_previous_input_user, "[YOU]")
        self._register_names([speaker])

        sentences = self.memory["sentence"]
        sentences.append([x, speaker] if to is None else [x, speaker, to])
        if _is_trainable(x, speaker):
            self.tokenizer.train([x])
        if _is_composer_source((x, speaker)):
            if self.chunk_composer.ready and not self._chunk_model_dirty:
                self.chunk_composer.observe(x)
            else:
                self._chunk_model_dirty = True

        overflow = len(sentences) - self.max_sentences + 1
        if overflow > 0:
            overflow += self.max_sentences // 100  # まとめて削り、索引の全再構築を毎回起こさない
            del sentences[:overflow]
            self.heart = max(0, self.heart - overflow)
            self.pre_heart = max(0, self.pre_heart - overflow)
            self._invalidate_indexes()

        self._unsaved += 1
        if save and self._unsaved >= self.autosave_every:
            self.save_data()

    def record(self):
        if self.current_voice:
            self.learn_sentence(self.current_voice, "!", to=self.last_input_user or None)
            self.evaluate()

    def evaluate(self):
        """フィードバック(!good / !bad)の評価"""
        sentences = self.memory["sentence"]
        if not sentences or sentences[-1][0] in SYSTEM_MARKERS:
            return
        if self.heart + 1 < len(sentences) - 1:
            flag = sentences[self.heart + 1][0]
            if flag in SYSTEM_MARKERS:
                logger.info("このメッセージは%s", "良い" if flag == "!good" else "悪い")
                # !good は人間が付けたものだけを信用する。採用元の !good を新しい発言へ複製すると、
                # 過去に間違って付いた !good が、採用されるたびに自動で増えていく (誤りの増幅)。
                if flag != "!good":
                    self.learn_sentence(flag, "!system")

    # ------------------------------------------------------------------
    # 索引
    # ------------------------------------------------------------------
    def update_tfidf_index(self):
        """TF-IDF索引と意味ベクトルを強制的に全再構築する"""
        self.index.rebuild(self.memory["sentence"])
        self._ensure_semantic(force=True)
        self.dense.sync(self.memory["sentence"], self.semantic_learner)

    COMMONNESS_MIN_SENTENCES = 200  # 記憶がこれより少ないと頻度は当てにならないので、ありふれているとは判断しない

    def _string_doc_ratio(self, text: str) -> float | None:
        """記憶の発言のうち、text を含むものの割合。結果は記憶が1割増えるまで使い回す。

        記憶が少なくて割合が当てにならないうちは None (分からない) を返す。
        """
        sentences = self.memory["sentence"]
        size = len(sentences)
        if size < self.COMMONNESS_MIN_SENTENCES:
            return None
        if abs(size - self._commonness_stamp) > 0.1 * max(size, 1):
            self._commonness_cache.clear()
            self._commonness_stamp = size
        ratio = self._commonness_cache.get(text)
        if ratio is None:
            ratio = sum(1 for entry in sentences if text in _entry_text(entry)) / size
            self._commonness_cache[text] = ratio
        return ratio

    END_MIN_COUNT = 10  # これより出現が少ない文字は、区切りかどうか判断しない

    def _char_end_ratio(self, char: str) -> float:
        """その文字の出現のうち、発言の末尾にある割合。記憶が1割増減するまで集計を使い回す。"""
        sentences = self.memory["sentence"]
        size = len(sentences)
        if not self._char_stamp or abs(size - self._char_stamp) > 0.1 * size:
            # 同じ発言の繰り返しに引きずられないよう、異なる発言だけを数える
            texts = {e[0].strip() for e in sentences if len(e) >= 2 and _is_trainable(e[0], e[1])}
            self._char_total = Counter(c for t in texts for c in t)
            self._char_end = Counter(t[-1] for t in texts)
            self._char_stamp = size
            self.contextual_word_replacer._rule_cache.clear()
        total = self._char_total[char]
        return self._char_end[char] / total if total >= self.END_MIN_COUNT else 0.0

    def _invalidate_indexes(self):
        """先頭削除・途中挿入でidxがずれたとき、各モデルの全再構築を予約する"""
        self.index.invalidate()
        self.dense.invalidate()
        self._reusable_cache.clear()
        self._translation_stamp = None
        self._role_stamp = None
        self._chunk_model_dirty = True

    def _ensure_index(self):
        self.index.sync(self.memory["sentence"])
        self._ensure_semantic()
        self.dense.sync(self.memory["sentence"], self.semantic_learner)
        self._ensure_translation()
        self._ensure_roles()

    def _ensure_semantic(self, force: bool = False):
        """意味ベクトルは重いので、記憶が一定量増減したときだけ再学習する"""
        sentences = self.memory["sentence"]
        trained = self._semantic_trained_size
        if not force and trained is not None:
            threshold = max(self.semantic_rebuild_interval, trained // 20)
            if abs(len(sentences) - trained) < threshold:
                return
        self.semantic_learner.train_from_memory(sentences, self.tokenizer)
        self._semantic_trained_size = len(sentences)

    def _ensure_chunk_model(self):
        """チャンク遷移モデルを必要時だけ再学習する。"""
        if self._chunk_model_dirty or not self.chunk_composer.ready:
            self.chunk_composer.train(self.memory["sentence"])
            self._chunk_model_dirty = False

    # ------------------------------------------------------------------
    # 返信探索
    # ------------------------------------------------------------------
    def is_next_ok(self) -> bool:
        sentences = self.memory["sentence"]
        if len(sentences) - 1 <= self.heart + 1:
            return False
        next_sen = sentences[self.heart + 1]
        curr_sen = sentences[self.heart]
        return (
            self.last_input_content != next_sen[0]
            and self.last_bot_response != next_sen[0]
            and next_sen[1] == curr_sen[1]
            and next_sen[1] != "!"
            and "!system" not in next_sen[1]
        )

    def is_available(self, d: float, b: int, type: int = 1) -> bool:  # noqa: A002 (互換性のため)
        sentences = self.memory["sentence"]
        tag = sentences[b + 2][0] if b + 2 < len(sentences) - 1 else None
        if type == 0:
            return tag == "!good" and d >= 0.6
        if type == 1:
            return tag != "!bad"
        return False

    def _has_good_tag(self, idx: int) -> bool:
        sentences = self.memory["sentence"]
        return any(
            idx + offset < len(sentences) and sentences[idx + offset][0] == "!good"
            for offset in (1, 2)
        )

    @staticmethod
    def _is_duplicate(reply: str, last_input: str, last_bot_resp: str, last_bot_base: str) -> bool:
        if len(reply) <= 2:
            return reply in (last_bot_resp, last_bot_base)
        return any(
            Levenshtein.normalized_similarity(reply, target) >= DUPLICATE_SIMILARITY
            for target in (last_input, last_bot_resp, last_bot_base)
        )

    def _is_valid_pair(self, idx: int) -> bool:
        """sentences[idx] -> sentences[idx+1] が返信ペアとして使えるか"""
        sentences = self.memory["sentence"]
        if idx < 0 or idx + 1 >= len(sentences):
            return False
        source, response = sentences[idx], sentences[idx + 1]
        response_text = response[0]
        #自分自身の過去の発言を発言の候補（ベース発言）とすることはできない。
        if response[1] in "!":
            return False
        if _is_system_or_marker(response):
            return False
        if response_text is None or not str(response_text).strip():
            return False
        if not _is_trainable(response_text, response[1]):
            return False
        if str(response[1]) == str(source[1]):
            return False
        if idx + 2 < len(sentences):
            if sentences[idx+2][1] == "!" and self._has_good_tag(idx+2):
                return False
        if idx + 2 < len(sentences) and sentences[idx + 2][0] == "!bad":
            return False
        return not self._is_duplicate(
            str(response_text),
            str(self.last_input_content or ""),
            str(self.last_bot_response or ""),
            str(self.last_bot_base or ""),
        )

    def _retrieval_profile(self) -> tuple[int, float, float, bool, str]:
        """記憶量に応じた検索条件を返す。初期は文字一致を緩め、意味検索への依存を避ける。"""
        n = self.index.doc_count
        if n < 40:
            return 1, 0.005, 0.020, False, "early"
        if n < 200:
            return 1, 0.015, 0.035, False, "growing"
        return (
            self.config.min_query_matches,
            self.config.min_tfidf_candidate_score,
            self.config.min_text_score,
            True,
            "mature",
        )

    def _collect_candidates(
        self, query_tokens: list[str], query_semantic=None, query_text: str = ""
    ) -> list[tuple[float, int]]:
        """(TF-IDFスコア, idx) の候補を返す。文字の一致 (TF-IDF) と意味の近さ (密ベクトル) の2経路。

        1. TF-IDF : 転置索引で絞り込み、コサイン類似度で採点する
        2. 意味検索: 入力文の意味ベクトルに近い発言を行列積で探す。文字がほとんど一致しなくても拾える。
                     TF-IDF側で拾えなかった分だけを少数追加する。

        返す値は常に「TF-IDFのコサイン」で、意味側の値は混ぜない (尺度が違うので、混ぜると後段の
        正規化や min_text_score の意味が崩れる)。意味の近さは _score_candidates が別の欄で持つ。
        意味だけで拾った候補の TF-IDF スコアは、実際に計算した値 (文字が合わなければ0に近い)。
        """
        cfg = self.config
        candidates = self._lexical_candidates(query_tokens)

        _min_matches, _candidate_floor, _reply_floor, dense_ready, phase = self._retrieval_profile()
        if query_semantic is not None and cfg.dense_candidates > 0 and dense_ready:
            seen = {idx for _, idx in candidates}
            query_vector = self.index.query_vector(query_tokens)
            added = 0
            short_query = _is_short_utterance(query_text)
            query_act = _dialogue_act(query_text) if short_query else "OTHER"
            # 短い相づちは意味ベクトルが巨大な汎用クラスタに吸い込まれやすい。
            # semantic-only 経路では高い閾値を要求し、会話行為も一致させる。
            dense_threshold = max(cfg.dense_only_min_sim, 0.78) if short_query else cfg.dense_only_min_sim
            for _sim, idx in self.dense.search(query_semantic, cfg.dense_candidates * 8, dense_threshold):
                if idx in seen or not self._is_valid_pair(idx):
                    continue
                if short_query:
                    candidate_act = _dialogue_act(_entry_text(self.memory["sentence"][idx]))
                    if query_act == "OTHER" or candidate_act != query_act:
                        continue
                text_score = self.index.cosine(query_vector, idx)
                if self._has_good_tag(idx):
                    text_score *= cfg.good_tag_multiplier  # 文字一致の候補と同じ扱い
                candidates.append((text_score, idx))
                added += 1
                if added >= cfg.dense_candidates:
                    break
        return candidates

    def _lexical_candidates(self, query_tokens: list[str]) -> list[tuple[float, int]]:
        """転置索引で絞り込み、(TF-IDFスコア, idx) の候補を返す。"""
        cfg = self.config
        query_vector = self.index.query_vector(query_tokens)
        if not query_vector:
            return []
        # 「bot、」由来の bo/ot/t、 や「って」だけで min_query_matches を満たせてしまうので、一致数は内容語で数える
        # 一致数は2-gramで数える。1文字の入力など、2-gramが索引に無いときだけ1文字を使う
        bigrams = [t for t in query_tokens if not t.startswith(UNIGRAM_MARK) and t in self.index.postings]
        query_set = set(self.index.content_tokens(bigrams or [t for t in query_tokens if t in self.index.postings]))

        min_required, candidate_floor, _reply_floor, _dense_ready, phase = self._retrieval_profile()
        min_matches = min(min_required, len(query_set))
        check_coverage = len(query_set) >= 4 and phase == "mature"

        # 1) 安いチェック(一致数・コサイン)だけで全候補をふるいにかける
        scored: list[tuple[float, int]] = []
        for idx, match_count in self.index.match_counts(query_set).items():
            if match_count < min_matches:
                continue
            if check_coverage and match_count / len(query_set) < cfg.min_coverage:
                continue
            score = self.index.cosine(query_vector, idx)
            if score <= candidate_floor:
                continue
            if self._has_good_tag(idx):
                score *= cfg.good_tag_multiplier
            scored.append((score, idx))

        # 2) 高スコア順に、重い妥当性チェック(編集距離)を通った上位だけを残す
        scored.sort(reverse=True)
        limit = cfg.max_scored_candidates
        candidates: list[tuple[float, int]] = []
        for score, idx in scored:
            if self._is_valid_pair(idx):
                candidates.append((score, idx))
                if 0 < limit <= len(candidates):
                    break
        return candidates

    def _recent_lines(self, x: str, u: str, predicate, limit: int) -> list[str]:
        """直近の会話ログから predicate を満たす発言を、新しい順に limit 件 (今回の入力は除く)"""
        log = self.latest_log
        prior = log[:-1] if log and log[-1] == [x, u] else log

        lines: list[str] = []
        for item in reversed(prior):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            text = item[0]
            if not isinstance(text, str) or not text.strip() or not predicate(item):
                continue
            lines.append(text)
            if len(lines) >= limit:
                break
        return lines

    def _recent_user_utterances(self, x: str, u: str) -> list[str]:
        """直近のユーザー発言 (新しい順、今回の入力は除く)"""
        return self._recent_lines(x, u, _is_user_entry, len(self.config.history_decay_weights))

    def _recent_bot_utterances(self, x: str, u: str) -> list[str]:
        """直近のボット自身の発言 (新しい順)"""
        return self._recent_lines(x, u, _is_bot_entry, len(self.config.bot_history_weights))

    def _embed_many(self, texts: list[str]):
        """発言たちの意味ベクトル (件数, dim)。意味空間が使えない・発言が無いときは None"""
        if not texts or not self.semantic_learner.ready:
            return None
        return self.semantic_learner.embed_texts(texts)

    @staticmethod
    def _context_role(entry) -> str:
        if _is_bot_entry(entry):
            return "bot"
        if _is_user_entry(entry):
            return "user"
        return "other"

    def _conversation_vector(self, x: str, u: str) -> list[tuple[str, dict[str, float]]]:
        """直近会話を発言単位・話者役割付きで保持 (新しい順、今回の入力は除く)。"""
        log = self.latest_log
        prior = log[:-1] if log and log[-1] == [x, u] else log
        result: list[tuple[str, dict[str, float]]] = []
        for item in reversed(prior):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            if not _is_trainable(item[0], item[1]):
                continue
            role = self._context_role(item)
            vector = self.index.query_vector(index_tokens(_entry_text(item)))
            if vector:
                result.append((role, vector))
            if len(result) >= self.config.context_lines:
                break
        return result

    def _context_score(self, idx: int, conversation_vector: list[tuple[str, dict[str, float]]]) -> float:
        """直近会話と候補直前の会話を、発言順・話者役割を対応させて比較する。"""
        if not conversation_vector:
            return 0.0
        sentences = self.memory["sentence"]
        historical: list[tuple[str, dict[str, float]]] = []
        pos = idx - 1
        floor = max(0, idx - self.config.history_lookback)
        while pos >= floor and len(historical) < self.config.context_lines:
            entry = sentences[pos]
            if len(entry) >= 2 and _is_trainable(entry[0], entry[1]):
                vector = self.index.query_vector(index_tokens(_entry_text(entry)))
                if vector:
                    historical.append((self._context_role(entry), vector))
            pos -= 1

        # 同じ新しさ同士を比較。役割が異なる組は加点しない。
        weights = (1.0, 0.65, 0.40, 0.25)
        total = 0.0
        for k, (role, current_vector) in enumerate(conversation_vector):
            if k >= len(historical):
                break
            old_role, old_vector = historical[k]
            if role == old_role:
                total += weights[min(k, len(weights) - 1)] * max(
                    0.0, _sparse_dot(current_vector, old_vector)
                )
        return total

    def _text_fit(self, a: str, b: str) -> float:
        """2つの発言の近さ。意味と文字の高い方。"""
        lexical = _sparse_dot(
            self.index.query_vector(index_tokens(a)), self.index.query_vector(index_tokens(b))
        )
        va, vb = self.semantic_learner.embed_text(a), self.semantic_learner.embed_text(b)
        semantic = float(va @ vb) if va is not None and vb is not None else 0.0
        return max(lexical, semantic, 0.0)

    def _conversation_fit(self, idx: int, x: str, u: str) -> float | None:
        """現在の会話と、参考元の発言の直前の会話の近さ (0〜1)。比べる履歴が無ければ None。

        新しい順に同じ位置どうしを比べる。ユーザーとボットの役割が違う組は0点。
        """
        current = self._recent_lines(
            x, u, lambda e: _is_trainable(e[0], e[1]) and e[0] != "init", self.config.context_lines
        )
        if not current:
            return None
        log = self.latest_log
        prior = log[:-1] if log and log[-1] == [x, u] else log
        roles = [
            self._context_role(e) for e in reversed(prior)
            if _is_trainable(e[0], e[1]) and e[0] != "init"
        ][: len(current)]

        sentences = self.memory["sentence"]
        before = []
        pos = idx - 1
        lowest = max(0, idx - self.config.history_lookback)
        while pos >= lowest and len(before) < len(current):
            entry = sentences[pos]
            if _is_trainable(entry[0], entry[1]):
                before.append(entry)
            pos -= 1

        total = weight_sum = 0.0
        for weight, text, role, old in zip((1.0, 0.65, 0.4, 0.25), current, roles, before):
            weight_sum += weight
            if role == self._context_role(old):
                total += weight * self._text_fit(text, _entry_text(old))
        return total / weight_sum if weight_sum else None

    def _turn_score(
        self,
        idx: int,
        predicate,
        lexical_vectors: list[dict[str, float]],
        semantic_vectors,
        weights: tuple[float, ...],
    ) -> float:
        """候補の直前の発言たち (predicate に合うものだけ、新しい順) と、実際の直近の発言たちの近さ。

        k 番目に新しい同士を比べ、古いほど weights[k] で減衰させる。
        近さは文字の近さ (TF-IDF) に、意味の近さ (密ベクトル) を history_semantic_ratio 倍して足す。
        意味の近さは候補間の相対ではなく、semantic_score_floor を下限とした絶対尺度で測る。
        """
        if not lexical_vectors:
            return 0.0
        cfg = self.config
        sentences = self.memory["sentence"]
        matrix = self.dense.matrix if semantic_vectors is not None else None
        floor = min(max(cfg.semantic_score_floor, 0.0), 0.99)
        score = 0.0
        k = 0
        pos = idx - 1
        lowest = max(0, idx - cfg.history_lookback)
        while pos >= lowest and k < len(lexical_vectors):
            entry = sentences[pos]
            if predicate(entry):
                near = self.index.cosine(lexical_vectors[k], pos)
                if matrix is not None and pos < self.dense.size and cfg.history_semantic_ratio:
                    sim = float(matrix[pos] @ semantic_vectors[k])
                    near += cfg.history_semantic_ratio * max(0.0, (sim - floor) / (1.0 - floor))
                score += near * weights[k]
                k += 1
            pos -= 1
        return score

    def _history_score(self, idx: int, history_vectors, history_semantic=None) -> float:
        """候補の直前のユーザー発言と、実際の直近のユーザー発言の近さ (古いほど減衰)"""
        return self._turn_score(
            idx, _is_user_entry, history_vectors, history_semantic, self.config.history_decay_weights
        )

    def _bot_history_score(self, idx: int, bot_vectors, bot_semantic=None) -> float:
        """候補の直前のボット発言と、実際に直前にボットが言ったことの近さ (古いほど減衰)

        同じ入力でも、ボットが何と言った後なのかで、ふさわしい返信は変わる。
        """
        return self._turn_score(
            idx, _is_bot_entry, bot_vectors, bot_semantic, self.config.bot_history_weights
        )

    def _score_candidates(
        self, candidates: list[tuple[float, int]], x: str, u: str, query_semantic=None
    ) -> list[_Candidate]:
        cfg = self.config

        history_vectors: list[dict[str, float]] = []
        history_semantic = None
        if cfg.history_score_weight:
            texts = self._recent_user_utterances(x, u)
            history_vectors = [self.index.query_vector(index_tokens(text)) for text in texts]
            history_semantic = self._embed_many(texts)
        bot_vectors: list[dict[str, float]] = []
        bot_semantic = None
        if cfg.bot_history_score_weight:
            texts = self._recent_bot_utterances(x, u)
            bot_vectors = [self.index.query_vector(index_tokens(text)) for text in texts]
            bot_semantic = self._embed_many(texts)
        conversation_vector = self._conversation_vector(x, u) if cfg.context_score_weight else {}
        style_vector: dict[str, float] = {}
        if cfg.chara_style_weight and self.chara_style:
            style_vector = self.index.query_vector(index_tokens(self.chara_style))
        # 候補すべての「入力との意味の近さ」を、密索引の行列積でまとめて求める
        semantics = (
            self.dense.similarities([idx for _, idx in candidates], query_semantic)
            if query_semantic is not None
            else [0.0] * len(candidates)
        )
        floor = min(max(cfg.semantic_score_floor, 0.0), 0.99)
        query_words = self._words(x) if cfg.translation_score_weight else []
        topic = self._topic_vector(x, u) if cfg.topic_score_weight else None
        topics = (
            self.dense.similarities([idx for _, idx in candidates], topic)
            if topic is not None else [0.0] * len(candidates)
        )
        sentences = self.memory["sentence"]
        roles = self._current_roles(x, u) if cfg.role_score_weight else []

        items = [
            _Candidate(
                idx=idx,
                text=text_score,
                good=self._has_good_tag(idx),
                context=self._context_score(idx, conversation_vector) if cfg.context_score_weight else 0.0,
                history=self._history_score(idx, history_vectors, history_semantic),
                bot=self._bot_history_score(idx, bot_vectors, bot_semantic) if bot_vectors else 0.0,
                style=self.index.cosine(style_vector, idx + 1) if style_vector else 0.0,
                semantic=semantics[n],
                translation=(
                    self.translation.score(query_words, self._words(_entry_text(sentences[idx + 1])))
                    if query_words else 0.0
                ),
                topic=max(0.0, (topics[n] - floor) / (1.0 - floor)),
                role=self._role_fit(_entry_text(sentences[idx + 1]), roles),
            )
            for n, (text_score, idx) in enumerate(candidates)
        ]

        text_norm = _normalize_scores([it.text for it in items])
        context_norm = _normalize_scores([it.context for it in items])
        history_norm = _normalize_scores([it.history for it in items])
        bot_norm = _normalize_scores([it.bot for it in items])
        style_norm = _normalize_scores([it.style for it in items])
        short = 0.20 if _is_short_utterance(x) else 1.0
        manual = self._manual_weights()
        weights = self.learned_weights or manual

        for i, it in enumerate(items):
            # 順番は _manual_weights と同じ
            it.features = (
                text_norm[i],
                history_norm[i],
                bot_norm[i],
                short * max(0.0, (it.semantic - floor) / (1.0 - floor)),
                it.translation,
                it.topic,
                it.role,
            )
            it.final = (
                sum(w * f for w, f in zip(weights, it.features))
                + cfg.context_score_weight * context_norm[i]
                + (cfg.good_tag_bonus * text_norm[i] if it.good else 0.0)
                + cfg.chara_style_weight * style_norm[i]
            )
        return items

    def _manual_weights(self) -> list[float]:
        cfg = self.config
        return [
            cfg.text_score_weight, cfg.history_score_weight, cfg.bot_history_score_weight,
            cfg.semantic_score_weight, cfg.translation_score_weight, cfg.topic_score_weight,
            cfg.role_score_weight,
        ]

    # ------------------------------------------------------------------
    # 誰が誰に
    # ------------------------------------------------------------------
    def _who(self, speaker) -> str | None:
        """話者IDを人にそろえる。自分の発言は ME。システム行などは None。"""
        name = str(speaker)
        if name in BOT_OUTPUT_SPEAKERS or name in self.my_names:
            return AddresseeEstimator.ME
        return self._person_name(name)

    def _call_names(self) -> dict[str, str]:
        """{本文中の呼び名: 人}。settings の "aliases": {"話者名": ["あだ名", ...]} も使う。"""
        names: dict[str, str] = {}
        for entry in self.memory["sentence"]:
            person = self._who(entry[1])
            if person and person != AddresseeEstimator.ME:
                names[person] = person
        for person, aliases in self.settings.get("aliases", {}).items():
            names.update({alias: person for alias in [person, *aliases]})
        names.update({name: AddresseeEstimator.ME for name in self.my_names})
        return {name: person for name, person in names.items() if name}

    def _ensure_addressee(self) -> dict[str, str]:
        names = self._call_names()
        size = len(self.memory["sentence"])
        stamp = self._addressee_stamp
        if not stamp or stamp[1] != len(names) or abs(size - stamp[0]) >= max(20, stamp[0] // 10):
            turns = []
            for entry in self.memory["sentence"]:
                who = self._who(entry[1])
                if who is None or not _is_trainable(entry[0], entry[1]):
                    turns.append(None if entry[0] not in SYSTEM_MARKERS else ("", "!mark", None))
                    continue
                to = self._who(entry[2]) if len(entry) > 2 else None
                turns.append((entry[0], who, to))
            turns = [t for t in turns if t is None or t[1] != "!mark"]
            self.addressee.fit(turns, names, self._cross_reply_score())
            self._addressee_stamp = (size, len(names))
        return names

    def _cross_reply_score(self):
        """学習用の返事らしさ。記憶を交互の2組に分け、もう一方で学んだモデルで測る (答えの丸暗記を避ける)。"""
        if not self.semantic_learner.ready:
            return None
        sentences = self.memory["sentence"]
        pairs = self._reply_pairs()
        models = [TranslationModel(), TranslationModel()]
        for fold, model in enumerate(models):
            model.fit([
                (self._words(_entry_text(sentences[i])), self._words(_entry_text(sentences[i + 1])))
                for i in pairs if (i // 50) % 2 != fold
            ])
        return lambda old, new, i: models[(i // 50) % 2].score(self._words(old), self._words(new))

    def identify(self, x: str, u: str, to: str | None = None) -> Address:
        """u の発言 x が誰に向けたものかを返す。to は返信先やメンションが分かる場合に指定する。"""
        speaker = self._who(u) or str(u)
        if to is not None:
            return Address(speaker, self._who(to) or to, 1.0, "explicit")
        self._ensure_index()
        names = self._ensure_addressee()
        history = [
            (item[0], self._who(item[1])) for item in reversed(self.latest_log)
            if item[0] != "init" and _is_trainable(item[0], item[1]) and self._who(item[1])
        ]
        reply_score = None
        if self.translation.table:
            reply_score = lambda old, new: self.translation.score(self._words(old), self._words(new))
        return self.addressee.estimate(x, speaker, history, names, reply_score)

    # ------------------------------------------------------------------
    # 立場 (話を切り出した人が言う言葉か、横から入る人の言葉か)
    # ------------------------------------------------------------------
    ROLE_DEPTH = 3  # 何人前の発言まで見るか

    def _current_roles(self, x: str, u: str) -> list[bool]:
        """k個前の発言をしたのは、返事をする自分か。"""
        log = self.latest_log
        prior = log[:-1] if log and log[-1] == [x, u] else log
        speakers = [
            self._who(item[1]) for item in reversed(prior)
            if item[0] != "init" and _is_trainable(item[0], item[1])
        ][: self.ROLE_DEPTH]
        return [who == self._role_me for who in speakers]

    def _memory_roles(self, idx: int) -> list[bool]:
        """記憶の返事 (idx+1) をした人は、返事先 (idx) のk個前の発言をした人か。"""
        sentences = self.memory["sentence"]
        responder = self._who(sentences[idx + 1][1])
        roles: list[bool] = []
        pos = idx - 1
        lowest = max(0, idx - self.config.history_lookback)
        while pos >= lowest and len(roles) < self.ROLE_DEPTH:
            entry = sentences[pos]
            if _is_trainable(entry[0], entry[1]):
                roles.append(self._who(entry[1]) == responder)
            pos -= 1
        return roles

    def _fit_roles(self, positions: Sequence[int]) -> None:
        """返事に使われた語ごとに、どの立場で言われたかを数える。キー None は全体。"""
        counts: Counter = Counter()
        for i in positions:
            words = {None, *self._words(_entry_text(self.memory["sentence"][i + 1]))}
            for k, value in enumerate(self._memory_roles(i)):
                for word in words:
                    counts[(word, k, value)] += 1
        self._role_counts = counts

    def _ensure_roles(self) -> None:
        if not self.config.role_score_weight or not self.semantic_learner.ready:
            return
        size = len(self.memory["sentence"])
        stamp = self._role_stamp
        if stamp and stamp[1] == self.semantic_learner.version and abs(size - stamp[0]) < max(20, stamp[0] // 10):
            return
        self._fit_roles(self._reply_pairs())
        self._role_stamp = (size, self.semantic_learner.version)

    def _role_fit(self, reply: str, current: list[bool]) -> float:
        """0〜1。今の自分の立場で言える返事なら1、別の立場でしか言われていない言葉ほど0に近い。"""
        counts = self._role_counts
        words = set(self._words(reply))
        if not counts or not words:
            return 1.0
        total = 0.0
        for k, value in enumerate(current):
            everyone = counts.get((None, k, True), 0) + counts.get((None, k, False), 0)
            base = (counts.get((None, k, value), 0) + 1.0) / (everyone + 2.0)
            ratios = []
            for word in words:
                seen = counts.get((word, k, True), 0) + counts.get((word, k, False), 0)
                ratios.append(math.log((counts.get((word, k, value), 0) + base) / (seen + 1.0) / base))
            total += min(0.0, sum(ratios) / len(ratios))
        return math.exp(total)

    # ------------------------------------------------------------------
    # 翻訳モデル・話題
    # ------------------------------------------------------------------
    def _words(self, text: str) -> list[str]:
        """意味空間と同じ切り方の語の列。意味空間が無ければ空。"""
        if not self.semantic_learner.ready:
            return []
        words = self._reply_token_cache.get(text)
        if words is None:
            if len(self._reply_token_cache) >= 50_000:
                self._reply_token_cache.clear()
            words = self._reply_token_cache[text] = self.semantic_learner._tokens(text)
        return words

    def _reply_pairs(self) -> list[int]:
        """学習に使う「発言 -> 返事」の発言側の位置。自分の出力("!")と !bad が付いた組は除く。"""
        sentences = self.memory["sentence"]
        result = []
        for i in range(len(sentences) - 1):
            source, reply = sentences[i], sentences[i + 1]
            if not (_is_trainable(source[0], source[1]) and _is_trainable(reply[0], reply[1])):
                continue
            if str(reply[1]) == "!" or str(source[1]) == str(reply[1]):
                continue
            if i + 2 < len(sentences) and sentences[i + 2][0] == "!bad":
                continue
            result.append(i)
        return result

    def _fit_translation(self, positions: Sequence[int]) -> None:
        sentences = self.memory["sentence"]
        positions = positions[-self.translation.max_pairs :]
        self.translation.fit([
            (self._words(_entry_text(sentences[i])), self._words(_entry_text(sentences[i + 1])))
            for i in positions
        ])

    def _ensure_translation(self) -> None:
        """記憶が1割増えるか、意味空間(語の切り方)が変わったら学習し直す。"""
        if not self.config.translation_score_weight or not self.semantic_learner.ready:
            return
        size = len(self.memory["sentence"])
        stamp = self._translation_stamp
        if stamp and stamp[1] == self.semantic_learner.version and abs(size - stamp[0]) < max(50, stamp[0] // 10):
            return
        self._reply_token_cache.clear()
        self._fit_translation(self._reply_pairs())
        self._translation_stamp = (size, self.semantic_learner.version)

    def _topic_vector(self, x: str, u: str):
        """直近の会話の意味ベクトルを、古いほど薄くして足したもの。"""
        texts = self._recent_lines(
            x, u, lambda e: _is_trainable(e[0], e[1]) and e[0] != "init", len(self.config.topic_decay_weights)
        )
        matrix = self._embed_many(texts)
        if matrix is None:
            return None
        vec = sum(w * row for w, row in zip(self.config.topic_decay_weights, matrix))
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-6 else None

    # ------------------------------------------------------------------
    # 重みの学習 (順位学習のロジスティック回帰)
    # ------------------------------------------------------------------
    RERANKER_FILE = "reranker.json"

    def _load_reranker(self) -> None:
        path = self.direc / self.RERANKER_FILE
        if not path.exists():
            return
        try:
            weights = json.loads(path.read_text(encoding="utf8"))["weights"]
            if len(weights) == len(self._manual_weights()):
                self.learned_weights = [float(w) for w in weights]
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("重みファイルを読めません: %s (%s)", path, e)

    def _ranking_examples(self, positions: Sequence[int]) -> list[list[tuple[tuple[float, ...], float]]]:
        """実際の「発言 -> 返事」ごとに、[(候補の特徴, 実際の返事との近さ)] を作る。"""
        sentences = self.memory["sentence"]
        saved = (self.latest_log, self.last_input_content, self.last_bot_response, self.last_bot_base)
        examples = []
        try:
            for i in positions:
                x, u = _entry_text(sentences[i]), str(sentences[i][1])
                actual = _entry_text(sentences[i + 1])
                self.latest_log = [list(e[:2]) for e in sentences[max(0, i - LOG_LIMIT + 1) : i + 1]]
                self.last_input_content, self.last_bot_response, self.last_bot_base = x, "", ""
                self._role_me = self._who(sentences[i + 1][1])
                tokens = list(dict.fromkeys(index_tokens(x)))
                semantic = self.semantic_learner.embed_text(x)
                candidates = [
                    c for c in self._collect_candidates(tokens, semantic, x)
                    if abs(c[1] - i) > 1  # 正解そのものは候補に入れない
                ]
                if len(candidates) < 2:
                    continue
                scored = self._score_candidates(candidates, x, u, semantic)
                scored = heapq.nlargest(40, scored, key=lambda it: it.features[0] + it.features[3])
                examples.append([
                    (it.features, self._text_fit(actual, _entry_text(sentences[it.idx + 1]))) for it in scored
                ])
        finally:
            self.latest_log, self.last_input_content, self.last_bot_response, self.last_bot_base = saved
            self._role_me = AddresseeEstimator.ME
        return examples

    @staticmethod
    def _top1_quality(examples, weights) -> float:
        """1位に選んだ返事が、実際の返事にどれだけ近いかの平均。"""
        return sum(
            max(ex, key=lambda item: sum(w * f for w, f in zip(weights, item[0])))[1] for ex in examples
        ) / len(examples)

    def train_reranker(self, max_queries: int = 600, min_queries: int = 100) -> dict | None:
        """重みを記憶から学習する。検証データで手動の重みより良いときだけ採用する。

        時間がかかるので会話中には呼ばない。結果は reranker.json に保存する。
        """
        if np is None:
            return None
        self._ensure_index()
        positions = self._reply_pairs()
        if len(positions) < min_queries or not self.semantic_learner.ready:
            logger.info("重みの学習: データが足りません (%d組)", len(positions))
            return None
        held = self._rng.sample(positions, min(max_queries, len(positions) // 5))
        held_set = set(held)
        previous = self.learned_weights
        self.learned_weights = None
        # 学習に使う組を翻訳モデルから外す (答えを覚えた状態で重みを決めないように)
        self._fit_translation([i for i in positions if i not in held_set])
        self._fit_roles([i for i in positions if i not in held_set])
        self._role_stamp = (len(self.memory["sentence"]), self.semantic_learner.version)
        self._translation_stamp = (len(self.memory["sentence"]), self.semantic_learner.version)
        examples = self._ranking_examples(held)
        self._translation_stamp = None  # 次の応答で全部の組から学習し直す
        self._role_stamp = None
        self.learned_weights = previous
        split = len(examples) * 3 // 4
        train, valid = examples[:split], examples[split:]
        diffs = []
        for ex in train:
            best = max(quality for _, quality in ex)
            good = [f for f, quality in ex if quality >= best - 0.05]
            bad = [f for f, quality in ex if quality < best - 0.2]
            for positive in good[:5]:
                for negative in bad[:10]:
                    diffs.append(np.subtract(positive, negative))
        if not diffs or not valid:
            return None
        data = np.array(diffs)
        manual = np.array(self._manual_weights())
        weights = manual.copy()
        for _ in range(500):
            p = 1.0 / (1.0 + np.exp(np.clip(data @ weights * 5.0, -30, 30)))
            gradient = -5.0 * (p[:, None] * data).mean(axis=0) + 0.01 * (weights - manual)
            weights = np.maximum(weights - 0.05 * gradient, 0.0)
        if weights.sum() <= 0:
            return None
        weights *= manual.sum() / weights.sum()  # near_tie_threshold の尺度を保つ
        result = {
            "manual": self._top1_quality(valid, manual),
            "learned": self._top1_quality(valid, weights),
            "weights": [round(float(w), 4) for w in weights],
        }
        result["adopted"] = result["learned"] > result["manual"]
        path = self.direc / self.RERANKER_FILE
        if result["adopted"]:
            self.learned_weights = result["weights"]
            path.write_text(json.dumps({"weights": result["weights"]}), encoding="utf8")
        else:
            self.learned_weights = None
            path.unlink(missing_ok=True)
        logger.info("重みの学習: %s", result)
        return result

    def _pick_best(self, scored: list[_Candidate], force: bool) -> _Candidate | None:
        cfg = self.config
        best = max(scored, key=lambda it: it.final)

        # 返信の根拠は「文字が合っている」か「意味が十分近い」のどちらか。尺度の違う2つの値は混ぜず、別々に判定する
        _min_matches, _candidate_floor, reply_floor, dense_ready, phase = self._retrieval_profile()
        # 合格ラインを超えた候補だけを残してから順位を付ける
        dense_ok = dense_ready and cfg.dense_candidates > 0
        passed = [
            it for it in scored
            if it.text > reply_floor or (dense_ok and it.semantic >= cfg.dense_only_min_sim)
        ]
        logger.debug("検索段階=%s / 記憶=%d / 返信閾値=%.3f", phase, self.index.doc_count, reply_floor)
        if not passed:
            logger.info(
                "返信見送り: TF-IDF類似度 (%.4f) も意味類似度 (%.4f) も不足 (force=%s)",
                best.text, best.semantic, force,
            )
            return None
        top = heapq.nlargest(max(2, cfg.near_tie_pool_size), passed, key=lambda it: it.final)
        best = top[0]

        # 僅差なら上位からランダムに選んで単調さを避ける
        if len(top) >= 2 and best.final - top[1].final < cfg.near_tie_threshold:
            pool = top[: cfg.near_tie_pool_size]
            floor = min(it.final for it in pool)
            weights = [max(0.05, it.final - floor + 0.15) for it in pool]
            best = self._rng.choices(pool, weights=weights, k=1)[0]
        return best

    def looking(self, x: str, u: str, reply: bool = True, force: bool = False) -> str | None:
        """過去の発言から最適な返信候補を探索"""
        logger.info("思考中: %s", x)
        sentences = self.memory["sentence"]
        if len(sentences) < 2 or not isinstance(x, str) or not x.strip():
            return None

        self._ensure_index()
        query_tokens = list(dict.fromkeys(index_tokens(x)))
        if not query_tokens:
            return None

        query_semantic = None
        if self.config.semantic_score_weight or self.config.dense_candidates:
            query_semantic = self.semantic_learner.embed_text(x)
        candidates = self._collect_candidates(query_tokens, query_semantic, x)
        if not candidates:
            logger.info("検索候補なし: TF-IDF・意味のどちらでも候補がありません (force=%s)", force)
            return None

        scored_candidates = self._score_candidates(candidates, x, u, query_semantic)
        best = self._pick_best(scored_candidates, force)
        if best is None:
            return None

        source, response = sentences[best.idx], sentences[best.idx + 1]
        # 既存検索で得た上位返信を材料に、チャンク合成を試す。失敗時は従来返信へ戻す。
        generated = None
        if self.chunk_generation_enabled:
            self._ensure_chunk_model()
            # 上位候補を返信文単位で重複排除し、少し広めに生成器へ渡す。
            seed_items = heapq.nlargest(48, scored_candidates, key=lambda it: it.final)
            seeds = []
            seen_seed_texts = set()
            seed_refs: dict[str, _Candidate] = {}  # 参考返信 -> その候補
            for item in seed_items:
                if item.idx + 1 >= len(sentences) or not _is_bot_entry(sentences[item.idx + 1]):
                    continue
                reply_text = str(sentences[item.idx + 1][0])
                if reply_text in seen_seed_texts:
                    continue
                # 確認1: 入力 <-> 参考元の発言
                input_fit = self._text_fit(x, _entry_text(sentences[item.idx]))
                if input_fit < self.config.ref_input_min:
                    continue
                # 確認2: 現在の会話 <-> 参考元の会話
                conversation_fit = self._conversation_fit(item.idx, x, u)
                if conversation_fit is not None and conversation_fit < self.config.ref_conversation_min:
                    continue
                seen_seed_texts.add(reply_text)
                seed_refs[reply_text] = item
                score = item.final + 0.3 * input_fit + 0.2 * (conversation_fit or 0.0)
                seeds.append((reply_text, max(1e-4, min(1.0, score))))
                if len(seeds) >= 24:
                    break
            generated = self.chunk_composer.compose(
                x,
                seeds,
                avoid=(self.last_bot_response, self.last_bot_base),
                # 確認3: 生成文 <-> 参考返信 (確認4の入力との近さは compose 内の既存の加点)
                reference_weight=self.config.gen_reference_weight,
                reference_min=self.config.gen_reference_min,
            )
            if generated:
                # heart や last_bot_base を、実際に基準にした参考返信にそろえる
                best = seed_refs[self.chunk_composer.last_reference]
                source, response = sentences[best.idx], sentences[best.idx + 1]
                logger.info("チャンク合成返信: %s", generated)
        if generated:
            response_text = generated
        else:
            response_text = response[0]
        logger.info(
            "類似: %s, idx: %d, TF-IDF: %.4f, context: %.4f, history: %.4f, bot: %.4f, "
            "style: %.4f, semantic: %.4f, final: %.3f%s, force=%s",
            source[0], best.idx, best.text, best.context, best.history, best.bot, best.style,
            best.semantic, best.final, " [★good優遇]" if best.good else "", force,
        )
        logger.info("返信: %s, idx: %d", response_text, best.idx + 1)

        self.last_input_similar = source[0]
        self.last_input_similar_user = source[1]
        self.heart = best.idx + 1
        self.last_bot_base_user = response[1]
        self.last_bot_base = response[0]
        return response_text

    # ------------------------------------------------------------------
    # 単語置換
    # ------------------------------------------------------------------
    @staticmethod
    def _person_name(speaker) -> str | None:
        """話者IDから人間の名前を取り出す。bot・システム・予約名ならNone。"""
        name = str(speaker)
        if name.startswith("!input-"):
            name = name[len("!input-"):]
        if not name or name.startswith("!") or name in BOT_SPEAKERS:
            return None
        return name

    def _register_names(self, speakers: Iterable[str]):
        """話者名と自分の名前をトークナイザーに登録する (本文中で必ず1語になる)"""
        names = {name for name in map(self._person_name, speakers) if name}
        names.update(self.my_names)
        self.tokenizer.register_words(names)

    def _has_protected_fusion(self, after: str, before: str) -> bool:
        """保護単語が単独の置換ではなく、他の単語とくっついたルールを生成するか判定する。"""
        protected = self.tokenizer.forced_words
        if not protected:
            return False

        b_tokens = self.tokenizer.tokenize(before, drop_threshold=0.4, extra_words=PLACEHOLDERS)
        a_tokens = self.tokenizer.tokenize(after, drop_threshold=0.4, extra_words=PLACEHOLDERS)

        # 1. トークン分割の時点で保護単語が他と癒着している場合
        if any(w in before and w not in b_tokens for w in protected):
            return True
        if any(w in after and w not in a_tokens for w in protected):
            return True

        # 2. 差分抽出の結果、保護単語が他の文字と合体した置換ルール（「今」->「華扇、今」等）になる場合
        rules = self.contextual_word_replacer.extract_token_replacements(b_tokens, a_tokens)
        for rule in rules:
            for side in ("".join(rule["old"]), "".join(rule["new"])):
                if side not in protected and any(w in side for w in protected):
                    return True
        return False

    FRAME_MIN_CHARS = 2  # 共通部分 (枠) がこれより短い組は、同じ言い回しとはみなさない

    def _strip_end(self, text: str) -> str:
        """末尾の区切り文字 (記憶から学んだもの) を落とす。「どうよ？」と「どうよ」を同じ枠にする。"""
        while text and self._char_end_ratio(text[-1]) >= ContextualWordReplacer.BOUNDARY_END_RATIO:
            # 絵文字の後ろの異体字セレクタなど (Unicodeの結合文字) は、直前の文字とまとめて落とす
            mark = unicodedata.category(text[-1]).startswith("M")
            text = text[:-2] if mark else text[:-1]
        return text

    def _is_reusable_pair(self, after: str, before: str) -> bool:
        """_check_reusable_pair の結果を覚える。不可だった組は、増えた記憶だけを調べ直す。"""
        size, names = len(self.memory["sentence"]), len(self.tokenizer.forced_words)
        cached = self._reusable_cache.get((after, before))
        start = 0
        if cached and cached[2] == names and cached[1] <= size:
            if cached[0] or cached[1] == size:
                return cached[0]
            start = max(0, cached[1] - 1)
        result = self._check_reusable_pair(after, before, start)
        self._reusable_cache[(after, before)] = (result, size, names)
        return result

    def _check_reusable_pair(self, after: str, before: str, start: int = 0) -> bool:
        """置換ルールの材料にしてよい組か。

        違う部分を伏せて残る前後の枠 (「〇〇ってどうよ」など) があり、かつ次のどちらかなら True。
          - その枠が、記憶の中でこの2つ以外の語にも使われている
          - 元の発言の語が、その返信でも使われている (「Xってどうよ」→「Xサイコー」)。
            この場合は学習した直後の1例でも、語を差し替える場所だと分かる
        名前だけの入れ替えは常に True。
        """
        names = sorted(self.tokenizer.forced_words, key=len, reverse=True)
        if names:
            pattern = re.compile("|".join(map(re.escape, names)))
            if pattern.sub("\0", after) == pattern.sub("\0", before):
                return True
        a, b = self._strip_end(after), self._strip_end(before)
        head = len(os.path.commonprefix([a, b]))
        tail = len(os.path.commonprefix([a[head:][::-1], b[head:][::-1]]))
        prefix, suffix = a[:head], a[len(a) - tail:]
        if head + tail < self.FRAME_MIN_CHARS:
            return False
        fillers = {a[head:len(a) - tail], b[head:len(b) - tail]}
        if any(len(f) > ContextualWordReplacer.MAX_RULE_CHARS for f in fillers):
            return False  # 伏せた部分が長いのは、語の違いではなく別の文
        old = b[head:len(b) - tail]
        sentences = self.memory["sentence"][start:]
        if old and any(
            _entry_text(source) == before and old in _entry_text(reply)
            for source, reply in zip(sentences, sentences[1:])
        ):
            return True
        for entry in sentences:
            text = _entry_text(entry)
            if not (prefix in text and suffix in text):
                continue
            text = self._strip_end(text)
            if len(text) <= head + tail or not (text.startswith(prefix) and text.endswith(suffix)):
                continue
            filler = text[head:len(text) - tail]
            if len(filler) <= ContextualWordReplacer.MAX_RULE_CHARS and filler not in fillers:
                return True
        return False

    def _replacement_history(self) -> tuple[list[str], list[str]]:
        """置換に使う履歴 (after, before)。枠を共有しない組は、過去に保存された分も使わない。"""
        pairs = [
            (a, b)
            for a, b in zip(self.word_replacer_memory_after, self.word_replacer_memory_before)
            if self._is_reusable_pair(a, b)
        ]
        return [a for a, _ in pairs], [b for _, b in pairs]

    def _remember_replacement(self, after: str, before: str):
        if not after or not before or after == before:
            return
        if DEFAULT_USER in (after, before):
            return

        if not self._is_reusable_pair(after, before):
            return

        # 保護単語が他の単語とくっつくルールが含まれるペアは記録しない
        if self._has_protected_fusion(after, before):
            return

        # 同一ペアが既にあれば削除し、最新の位置に移す
        pairs = list(zip(
            self.word_replacer_memory_after,
            self.word_replacer_memory_before,
        ))

        pairs = [
            (a, b) for a, b in pairs
            if (a, b) != (after, before)
        ]
        pairs.append((after, before))

        self.word_replacer_memory_after = [a for a, _ in pairs]
        self.word_replacer_memory_before = [b for _, b in pairs]

        self.memory["word_replacer_memory_after"] = self.word_replacer_memory_after
        self.memory["word_replacer_memory_before"] = self.word_replacer_memory_before

    def _remember_name_echo(self, result: str, base: str):
        """返信の結果 (置換後) と元の発言の差を履歴に残す。ただし名前が変わったときだけ。

        置換の結果をそのまま全部記録し直すと、一度でも誤った置換 (「まったく」→「まぃく」など) が
        起きたとき、それが新しい正規ルールとして学習されて永久に再生産される。
        名前の入れ替え (会話の間ずっと引き継ぎたいもの) だけを引き継ぐ。
        """
        names = sorted(self.tokenizer.forced_words, key=len, reverse=True)
        if not names or result == base:
            return
        # 名前の部分を伏せると同じ文になる場合 (＝名前だけが入れ替わった場合) に限る。
        # チャンク合成の返信は元の発言と別の文なので、丸ごと置換ルールにしてはいけない
        pattern = re.compile("|".join(map(re.escape, names)))
        if pattern.sub("\0", base) == pattern.sub("\0", result):
            self._remember_replacement(result, base)

    def _remember_self_name(self, author) -> None:
        """返信の元の発言者の名前 → 自分の名前、の置換を履歴に残す。

        新しい履歴ほど優先されるので、複数ある自分の名前は逆順に積んで、
        先頭の名前が最優先になるようにする。
        """
        name = self._person_name(author)
        if name is None:
            return
        for my_name in reversed(self.my_names):
            self._remember_replacement(my_name, name)

    def forget_replacements(self, *texts: str) -> int:
        """置換履歴から、指定した文字列を含むペアをすべて消す (汚染された履歴の掃除用)。消した件数を返す。

        例: bot.forget_replacements("まぃく", "ぃ")
        """
        pairs = [
            (a, b)
            for a, b in zip(self.word_replacer_memory_after, self.word_replacer_memory_before)
            if not any(text and (text in a or text in b) for text in texts)
        ]
        removed = len(self.word_replacer_memory_after) - len(pairs)
        self.word_replacer_memory_after = [a for a, _ in pairs]
        self.word_replacer_memory_before = [b for _, b in pairs]
        self.memory["word_replacer_memory_after"] = self.word_replacer_memory_after
        self.memory["word_replacer_memory_before"] = self.word_replacer_memory_before
        self.contextual_word_replacer._rule_cache.clear()
        self._reusable_cache.clear()
        self._unsaved += 1
        self.save_data()
        return removed

    def _truncate_replacer_memory(self):
        """置換履歴のサイズ制御"""
        limit = self.maximum_word_replacer_memory * (len(self.my_names) + 1)
        self.word_replacer_memory_after = self.word_replacer_memory_after[-limit:]
        self.word_replacer_memory_before = self.word_replacer_memory_before[-limit:]
        self.memory["word_replacer_memory_after"] = self.word_replacer_memory_after
        self.memory["word_replacer_memory_before"] = self.word_replacer_memory_before

    def _learned_reply(self, term: str) -> str | None:
        """term だけの発言に対して教えられた返信 (「PHP===...」の形)。新しいものを優先する。"""
        sentences = self.memory["sentence"]
        key = self._strip_end(term.strip()).casefold()
        if not key:
            return None
        for idx in range(len(sentences) - 2, -1, -1):
            source, reply = sentences[idx], sentences[idx + 1]
            if (
                str(reply[1]) == "!output"
                and _is_bot_entry(reply)
                and self._strip_end(_entry_text(source).strip()).casefold() == key
            ):
                return _entry_text(reply)
        return None

    def _apply_knowledge(self, result: str, x: str) -> str:
        """置換で入力から持ち込んだ語を知っていれば、その内容を返事に反映する。"""
        if self.knowledge_mode not in ("replace", "append"):
            return result
        names = self.tokenizer.forced_words
        for _old, term in self.contextual_word_replacer.last_applied:
            if term in names or term not in x:
                continue
            learned = self._learned_reply(term)
            if learned is None:
                continue
            logger.info("知識を反映: %s -> %s", term, learned)
            return learned if self.knowledge_mode == "replace" else f"{result} {learned}"
        return result

    def _remember_speaker_replacements(self, speaker: str):
        """話者名の置換 (入力者 <-> 類似発言の話者 / 自分の名前) を履歴に残す"""
        if "!system" in speaker:
            return
        speaker_name = self._person_name(speaker)
        similar_name = self._person_name(self.last_input_similar_user)

        if speaker_name and similar_name:
            self._remember_replacement(speaker_name, similar_name)
        elif speaker_name:  # 類似発言は自分(bot)のもの
            for my_name in reversed(self.my_names):
                self._remember_replacement(speaker_name, my_name)
        elif similar_name:  # 今の入力は自分(bot)のもの
            for my_name in reversed(self.my_names):
                self._remember_replacement(my_name, similar_name)

    # ------------------------------------------------------------------
    # 会話の入出力
    # ------------------------------------------------------------------
    def _push_log(self, text: str, speaker: str):
        entry = [text, speaker]
        if entry != self.latest_log[-1]:
            self.latest_log.append(entry)
        if len(self.latest_log) > LOG_LIMIT:
            self.latest_log = self.latest_log[-LOG_LIMIT:]

    def _push_user_log(self, value: str):
        self.user_log.append(value)
        self.user_log.pop(0)

    def _mark_bot_turn(self):
        if "!" not in self.last_user:
            self.last_user_replied = self.last_user
            self._push_user_log("!")

    def _insert_feedback_marker(self, x: str):
        """!good / !bad を、直前に返した発言の直後に挿入する"""
        if x not in SYSTEM_MARKERS:
            return
        sentences = self.memory["sentence"]
        pos = self.heart + 1
        if pos == len(sentences) or (pos < len(sentences) and sentences[pos][0] != x):
            sentences.insert(pos, [x, "!system"])
            self._invalidate_indexes()  # 途中挿入でidxがずれるため全再構築

    def speak_freely(self, is_active_learning: bool = True) -> str | None:
        result = self.current_voice
        self._mark_bot_turn()
        if result is None:
            return None

        self._remember_name_echo(result, self.last_bot_base)
        self._remember_self_name(self.last_bot_base_user)
        self._truncate_replacer_memory()

        self.last_previous_input_user = self.last_input_user
        self.last_previous_input_content = self.last_input_content
        self.last_bot_response = result
        self._push_log(result, "!")
        return result

    def next_speak(self, is_active_learning: bool = True) -> str | None:
        if not self.is_next_ok():
            return None

        self.heart += 1
        base_text, base_user = self.memory["sentence"][self.heart][:2]
        self.last_bot_base = base_text
        self.last_bot_base_user = base_user
        self._mark_bot_turn()

        result = self.contextual_word_replacer.execute_replace(
            base_text, *self._replacement_history(), self.tokenizer.tokenize,
            self_names=self.my_names, base_speaker=self._person_name(base_user) or "",
        )
        result = result.replace("[YOU]", self.last_user)
        result = result.replace("[ME]", self._my_name())
        self._remember_name_echo(result, base_text)
        self._remember_self_name(base_user)
        self._truncate_replacer_memory()

        self.last_bot_response = result
        self._push_log(result, "!")  # 次の文脈チェックで参照できるように残す
        return result

    def receive(
        self,
        x: str,
        u: str,
        is_active_learning: bool = True,
        reply: bool = True,
        force: bool = False,
        to: str | None = None,
    ) -> str | None:
        if x is None or u is None:
            return None

        self.pre_heart = self.heart
        self.last_input_content = x
        self.last_input_user = u

        if "!" not in u:
            self.last_user = u
            self._push_user_log(u)
        self._register_names([u])

        if x in SYSTEM_MARKERS:  # 評価は会話ではないので、学習も検索もしない
            self._insert_feedback_marker(x)
            self.current_voice = None
            if is_active_learning:
                self.save_data()
            return None
        self.last_address = self.identify(x, u, to)  # 今の発言を履歴に入れる前に判断する
        logger.info("宛先: %s -> %s (%.2f, %s)", u, self.last_address.to,
                    self.last_address.confidence, self.last_address.reason)
        if is_active_learning:
            self.learn_sentence(x, u, to=to)
        self._push_log(x, u)
        if (
            self.silent_when_not_addressed and not force
            and self.last_address.to not in (None, AddresseeEstimator.ME)
            and self.last_address.confidence > 0.5  # 他の人宛ての確率が、それ以外の合計より高い
        ):
            self.current_voice = None
            return None

        result = self.looking(x, u, reply=reply, force=force)
        if result is None:
            self.current_voice = None
            return None

        self._remember_replacement(x, self.last_input_similar)
        self._remember_speaker_replacements(u)
        # 返信の元の発言者が自分の名前を名乗っていたら、自分の名前に直す
        # (これを speak_freely まで待つと、最初の1回目の返信には間に合わない)
        self._remember_self_name(self.last_bot_base_user)
        self._truncate_replacer_memory()

        result = self.contextual_word_replacer.execute_replace(
            result, *self._replacement_history(), self.tokenizer.tokenize,
            self_names=self.my_names, base_speaker=self._person_name(self.last_bot_base_user) or "",
        )
        result = self._apply_knowledge(result, x)
        result = result.replace("[YOU]", self.last_user)
        result = result.replace("[ME]", self._my_name())

        self.current_voice = result
        logger.info("座標: %d / ログ: %s / 心の声: %s", self.heart, self.user_log, result)
        return result

    # ------------------------------------------------------------------
    # ゲッター
    # ------------------------------------------------------------------
    def get_settings(self) -> dict:
        return self.settings

    def get_memory(self) -> dict:
        return self.memory

    def get_current_voice(self) -> str | None:
        return self.current_voice

    def get_last_bot_response(self) -> str:
        return self.last_bot_response

    def get_last_user(self) -> str:
        return self.last_user


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Himawaria 動作テスト")
    parser.add_argument("directory", nargs="?", default="kasen", help="記憶ディレクトリ")
    parser.add_argument("--log-file", help="ログをこのファイルにも書き出す")
    parser.add_argument("--quiet", action="store_true", help="ログをWARNING以上だけにする")
    args = parser.parse_args()

    setup_logging(logging.WARNING if args.quiet else logging.INFO, args.log_file)
    bot = Himawaria(args.directory)

    print("--- 初期学習中 ---")
    bot.update_tfidf_index()
    print("重みの学習:", bot.train_reranker())

    print("\n--- 会話テスト ---")
    print("応答:", bot.receive("こんにちは", "ユーザー", is_active_learning=True))

    print("\n--- 単語の演算テスト ---")
    for word, score in bot.semantic_learner.arithmetic(
        positive=["私", "名前"], top_n=3
    ):
        print(f"  単語: {word} (意味類似度: {score:.4f})")