"""memory.json の !good を点検・整理する。既定は表示だけ (何も書き換えない)。

使い方 (必ずbotを止めてから。botは autosave で memory.json を上書きするため):
  python audit_good.py kasen/memory.json                  # 疑わしい返信の一覧を見る
  python audit_good.py kasen/memory.json --drop "返信の全文"  # その返信の !good を全部外す (確認用に --apply なしなら表示のみ)
  python audit_good.py kasen/memory.json --dedupe --apply   # 同じ返信の !good を最初の1個だけ残す。強力なので注意:
                                                            # 「うん」のような短い返信の正当な !good まで外れる。普通は --drop で個別に
外すのは「!good」の行だけで、会話の本文は消さない。--apply のときは先にバックアップを作る。
"""
import argparse, json, shutil, time
from collections import defaultdict

MARK = ("!good", "!bad")

def good_entries(sentences):
    """(!goodの位置, 返信の位置, 返信の文, 元発言の文) を全部集める"""
    found = []
    for i, (text, speaker) in enumerate(sentences):
        if text != "!good" or speaker != "!system":
            continue
        j = i - 1
        while j >= 0 and sentences[j][0] in MARK:   # 連続する評価行は飛ばす
            j -= 1
        if j < 1:
            continue
        k = j - 1
        while k >= 0 and sentences[k][0] in MARK:
            k -= 1
        found.append((i, j, sentences[j][0], sentences[k][0] if k >= 0 else ""))
    return found

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("memory"); ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--dedupe", action="store_true"); ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    data = json.load(open(a.memory, encoding="utf8"))
    s = data["sentence"]
    groups = defaultdict(list)
    for entry in good_entries(s):
        groups[entry[2]].append(entry)

    print(f"!good 付きの返信: 延べ {sum(map(len, groups.values()))} 件 / 種類 {len(groups)}")
    print(f"\n同じ返信に !good が {a.min_count} 回以上付いたもの (増幅の疑い。回数順):")
    ranked = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    shown = 0
    for reply, items in ranked:
        if len(items) < a.min_count:
            break
        shown += 1
        print(f"\n[{len(items)}回] {reply[:60]!r}  (最初: #{items[0][0]})")
        for _, _, _, src in items[:4]:
            print(f"     元発言の例: {src[:50]!r}")
    if not shown:
        print("  (該当なし)")

    remove = set()
    for reply, items in groups.items():
        if reply in a.drop:
            remove |= {it[0] for it in items}
        elif a.dedupe and len(items) > 1:
            remove |= {it[0] for it in items[1:]}
    print(f"\n外す !good 行: {len(remove)} 件" + ("" if a.apply else "  (表示のみ。--apply で実行)"))
    if a.apply and remove:
        backup = f"{a.memory}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copy2(a.memory, backup)
        data["sentence"] = [e for i, e in enumerate(s) if i not in remove]
        json.dump(data, open(a.memory, "w", encoding="utf8"), ensure_ascii=False)
        print(f"バックアップ: {backup} / 書き込み完了 (起動時に索引は自動で作り直されます)")

if __name__ == "__main__":
    main()