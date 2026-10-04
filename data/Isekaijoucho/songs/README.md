# 歌曲与完整歌词

[catalog.json](catalog.json) 收录 38 首歌曲的完整歌词，正文位于每首歌的 `full_text` 字段。歌词来自用户提供的 UTF-8 TXT 文件，已按歌名逐一匹配原有 Piapro 作品 ID；`metadata_only` 为 `false`，`downloaded_lyrics` 为 38，`downloaded_by_agent` 为 0。

`lyrics_path` 相对于 `data/Isekaijoucho/`，指向保留原始字节的 TXT；`original_sha256` 用于校验原件，`version_id` 对应数据库版本和歌词导入记录。`full_text` 仅移除可选 UTF-8 BOM 并将换行统一为 LF，保留歌词段落、空行和标点。来源链接仍保留在 `url` 中。

原件、数据库正文、歌词库及歌曲索引已逐首核对；[歌词库](../lyrics/library.json)中的训练、验证、测试归属保持原有划分。数据来源及权利说明见[数据说明](../README.md#权利与来源)。

## 按歌曲查看原文

| 歌曲 | 歌词原件 | 原始来源 |
| --- | --- | --- |
| 深海のフレイム | [TXT](../lyrics/incoming/%E6%B7%B1%E6%B5%B7%E3%81%AE%E3%83%95%E3%83%AC%E3%82%A4%E3%83%A0_isekaijoucho_202610041859.txt) | [Piapro](https://piapro.jp/t/cz9f) |
| 永久に枯れぬ花 | [TXT](../lyrics/incoming/%E6%B0%B8%E4%B9%85%E3%81%AB%E6%9E%AF%E3%82%8C%E3%81%AC%E8%8A%B1_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/DaG4) |
| FARAWAY | [TXT](../lyrics/incoming/FARAWAY_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/7zgH) |
| モシモノセカイ | [TXT](../lyrics/incoming/%E3%83%A2%E3%82%B7%E3%83%A2%E3%83%8E%E3%82%BB%E3%82%AB%E3%82%A4_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/lsLH) |
| まぼろしの行方 | [TXT](../lyrics/incoming/%E3%81%BE%E3%81%BC%E3%82%8D%E3%81%97%E3%81%AE%E8%A1%8C%E6%96%B9_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/pdHW) |
| ラケナリアの夢 | [TXT](../lyrics/incoming/%E3%83%A9%E3%82%B1%E3%83%8A%E3%83%AA%E3%82%A2%E3%81%AE%E5%A4%A2_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/dWTd) |
| LOVEぃ | [TXT](../lyrics/incoming/LOVE%E3%81%83_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/eIzE) |
| BREATHE | [TXT](../lyrics/incoming/BREATHE_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/bmeD) |
| ETERNAL | [TXT](../lyrics/incoming/ETERNAL_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/YFZq) |
| みらいのかたち | [TXT](../lyrics/incoming/%E3%81%BF%E3%82%89%E3%81%84%E3%81%AE%E3%81%8B%E3%81%9F%E3%81%A1_isekaijoucho_202610041900.txt) | [Piapro](https://piapro.jp/t/XwRC) |
| 果てなきソラへ | [TXT](../lyrics/incoming/%E6%9E%9C%E3%81%A6%E3%81%AA%E3%81%8D%E3%82%BD%E3%83%A9%E3%81%B8_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/i-46) |
| アンビバレント | [TXT](../lyrics/incoming/%E3%82%A2%E3%83%B3%E3%83%93%E3%83%90%E3%83%AC%E3%83%B3%E3%83%88_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/Yapr) |
| 眠りゆく芽吹き | [TXT](../lyrics/incoming/%E7%9C%A0%E3%82%8A%E3%82%86%E3%81%8F%E8%8A%BD%E5%90%B9%E3%81%8D_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/C7HQ) |
| システムズコア | [TXT](../lyrics/incoming/%E3%82%B7%E3%82%B9%E3%83%86%E3%83%A0%E3%82%BA%E3%82%B3%E3%82%A2_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/kR4Z) |
| ANGELIC | [TXT](../lyrics/incoming/ANGELIC_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/g8x9) |
| 描き続けた君へ | [TXT](../lyrics/incoming/%E6%8F%8F%E3%81%8D%E7%B6%9A%E3%81%91%E3%81%9F%E5%90%9B%E3%81%B8_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/mxZx) |
| そして白に還る | [TXT](../lyrics/incoming/%E3%81%9D%E3%81%97%E3%81%A6%E7%99%BD%E3%81%AB%E9%82%84%E3%82%8B_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/yJ2e) |
| ラピスのお人形 | [TXT](../lyrics/incoming/%E3%83%A9%E3%83%94%E3%82%B9%E3%81%AE%E3%81%8A%E4%BA%BA%E5%BD%A2_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/mk3w) |
| キミ消失セカイ | [TXT](../lyrics/incoming/%E3%82%AD%E3%83%9F%E6%B6%88%E5%A4%B1%E3%82%BB%E3%82%AB%E3%82%A4_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/04e1) |
| 生存 | [TXT](../lyrics/incoming/%E7%94%9F%E5%AD%98_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/g1l9) |
| 暮れなずむ約束 | [TXT](../lyrics/incoming/%E6%9A%AE%E3%82%8C%E3%81%AA%E3%81%9A%E3%82%80%E7%B4%84%E6%9D%9F_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/cUV9) |
| かたちなきもの | [TXT](../lyrics/incoming/%E3%81%8B%E3%81%9F%E3%81%A1%E3%81%AA%E3%81%8D%E3%82%82%E3%81%AE_isekaijoucho_202610041901.txt) | [Piapro](https://piapro.jp/t/G8D0) |
| 泡沫 | [TXT](../lyrics/incoming/%E6%B3%A1%E6%B2%AB_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/Qh9F) |
| パンドラコール | [TXT](../lyrics/incoming/%E3%83%91%E3%83%B3%E3%83%89%E3%83%A9%E3%82%B3%E3%83%BC%E3%83%AB_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/aSt1) |
| 刻印 | [TXT](../lyrics/incoming/%E5%88%BB%E5%8D%B0_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/mFFg) |
| ARCADIA | [TXT](../lyrics/incoming/ARCADIA_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/GAj2) |
| 霞がついてくる | [TXT](../lyrics/incoming/%E9%9C%9E%E3%81%8C%E3%81%A4%E3%81%84%E3%81%A6%E3%81%8F%E3%82%8B_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/7zBL) |
| 誰もいない絵で | [TXT](../lyrics/incoming/%E8%AA%B0%E3%82%82%E3%81%84%E3%81%AA%E3%81%84%E7%B5%B5%E3%81%A7_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/ctmb) |
| ディメンション | [TXT](../lyrics/incoming/%E3%83%87%E3%82%A3%E3%83%A1%E3%83%B3%E3%82%B7%E3%83%A7%E3%83%B3_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/7WFN) |
| ヰ世界の宝石譚 | [TXT](../lyrics/incoming/%E3%83%B0%E4%B8%96%E7%95%8C%E3%81%AE%E5%AE%9D%E7%9F%B3%E8%AD%9A_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/EnDW) |
| 深淵 | [TXT](../lyrics/incoming/%E6%B7%B1%E6%B7%B5_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/tLvg) |
| シリウスの心臓 | [TXT](../lyrics/incoming/%E3%82%B7%E3%83%AA%E3%82%A6%E3%82%B9%E3%81%AE%E5%BF%83%E8%87%93_isekaijoucho_202610041902.txt) | [Piapro](https://piapro.jp/t/S1w7) |
| 斯く美しき造花 | [TXT](../lyrics/incoming/%E6%96%AF%E3%81%8F%E7%BE%8E%E3%81%97%E3%81%8D%E9%80%A0%E8%8A%B1_isekaijoucho_202610041903.txt) | [Piapro](https://piapro.jp/t/rFnn) |
| とめどなき白情 | [TXT](../lyrics/incoming/%E3%81%A8%E3%82%81%E3%81%A9%E3%81%AA%E3%81%8D%E7%99%BD%E6%83%85_isekaijoucho_202610041903.txt) | [Piapro](https://piapro.jp/t/oaHL) |
| いろはに咲きて | [TXT](../lyrics/incoming/%E3%81%84%E3%82%8D%E3%81%AF%E3%81%AB%E5%92%B2%E3%81%8D%E3%81%A6_isekaijoucho_202610041903.txt) | [Piapro](https://piapro.jp/t/q3mE) |
| ハイドレンジア | [TXT](../lyrics/incoming/%E3%83%8F%E3%82%A4%E3%83%89%E3%83%AC%E3%83%B3%E3%82%B8%E3%82%A2_isekaijoucho_202610041903.txt) | [Piapro](https://piapro.jp/t/uMip) |
| ジオラマドラマ | [TXT](../lyrics/incoming/%E3%82%B8%E3%82%AA%E3%83%A9%E3%83%9E%E3%83%89%E3%83%A9%E3%83%9E_isekaijoucho_202610041903.txt) | [Piapro](https://piapro.jp/t/-mIL) |
| 物語りのワルツ | [TXT](../lyrics/incoming/%E7%89%A9%E8%AA%9E%E3%82%8A%E3%81%AE%E3%83%AF%E3%83%AB%E3%83%84_isekaijoucho_202610041903.txt) | [Piapro](https://piapro.jp/t/bZDA) |
