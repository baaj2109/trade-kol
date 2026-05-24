# trade-kol

**MXF 小型台指期 60-min Donchian Channel 突破策略**

## 策略概要

- **進場**: 價格突破過去 N 根 K 線最高點（stop entry）
- **出場**: 價格跌破過去 M 根 K 線中點 (midpoint)
- **方向**: 只做多，單一持倉

## 最佳參數

| 參數 | 值 |
|------|----|
| Enter | 3 |
| Exit | 30 |
| Midpoint exit | true |
| Max position | 1 |
| 時間框架 | 60-min |

## 績效（2018–2026, 扣成本 2.44 pts/RT）

| 指標 | 數值 |
|------|------|
| 淨利 | +176,463 pts |
| B&H | +31,566 pts |
| 超越 B&H | +144,897 pts |
| 年交易次數 | ~512 |
| 勝率 | ~66% |
| Max DD | ~3.5% |

## 檔案說明

| 檔案 | 說明 |
|------|------|
| `trade_donchian_60m.py` | Shioaji 可部署下單腳本 |
| `test_donchian_channel.py` | Pine Script 邏輯回測 |
| `walk_forward.py` | Walk-forward 驗證 |
| `boost_trades.py` | 參數掃描與交易頻率最佳化 |
| `test_full_cycle.py` | 年度明細分析 |
| `mxf_2018_60min.csv` | MXF 60-min 歷史資料 |

## 部署

```bash
uv run trade_donchian_60m.py        # 模擬模式
uv run trade_donchian_60m.py t      # 實單模式
```

需設定環境變數 `SHIOAJI_API_KEY`, `SHIOAJI_SECRET_KEY`, `CA_CERT_PATH`, `CA_PASSWORD`（在 `.env` 中）
