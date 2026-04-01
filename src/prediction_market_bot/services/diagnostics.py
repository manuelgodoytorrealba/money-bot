from __future__ import annotations


def analyze_latency_performance(metrics: dict) -> dict:
    trades = int(metrics.get("total_trades", 0) or 0)
    timeout_rate = float(metrics.get("timeout_rate", 0.0) or 0.0)
    avg_net_pnl = float(metrics.get("avg_net_pnl", 0.0) or 0.0)
    capture_ratio = float(metrics.get("avg_edge_capture_ratio", 0.0) or 0.0)
    avg_edge_survival_time_ms = float(metrics.get("avg_edge_survival_time_ms", 0.0) or 0.0)
    event_trades = int(metrics.get("event_trades", 0) or 0)
    event_avg_pnl = float(metrics.get("event_avg_pnl", 0.0) or 0.0)
    has_velocity_metric = "avg_velocity_entry" in metrics
    avg_velocity_entry = float(metrics.get("avg_velocity_entry", 0.0) or 0.0)
    avg_trade_duration = float(metrics.get("avg_trade_duration", 0.0) or 0.0)
    avg_entry_latency_ms = float(metrics.get("avg_entry_latency_ms", 0.0) or 0.0)
    trades_by_regime = dict(metrics.get("trades_by_regime", {}) or {})
    pnl_by_regime = dict(metrics.get("pnl_by_regime", {}) or {})
    pnl_by_asset = dict(metrics.get("pnl_by_asset", {}) or {})

    status = "neutral"
    primary_reason = "No hay suficiente evidencia todavía"
    secondary_reasons: list[str] = []
    recommendations: list[str] = []
    confidence = 0.55

    if trades == 0:
        return {
            "status": "neutral",
            "primary_reason": "No hay activos con contexto explotable",
            "secondary_reasons": [],
            "confidence": 1.0,
            "recommendations": [
                "seguir observando el mercado",
                "buscar activos en contexto ACTIVE o HIGH_OPPORTUNITY",
                "priorizar activos con referencia externa util cuando aparezcan",
            ],
        }

    if has_velocity_metric and avg_velocity_entry <= 0.0:
        return {
            "status": "neutral",
            "primary_reason": "No hay movimiento real",
            "secondary_reasons": ["El sistema no genera dinero porque el activo seleccionado no tiene movimiento"],
            "confidence": 0.95,
            "recommendations": [
                "esperar impulso real antes de operar",
                "filtrar activos sin velocidad",
            ],
        }

    if avg_net_pnl > 0:
        status = "profitable"
        primary_reason = "El motor está capturando edge neto positivo"
        confidence = 0.75
    elif avg_net_pnl < 0:
        status = "losing"
        primary_reason = "La estrategia está perdiendo dinero neto"
        confidence = 0.75

    if timeout_rate >= 0.8:
        primary_reason = "El precio no converge antes del timeout"
        confidence = max(confidence, 0.9)
        recommendations.extend(
            [
                "reducir timeout",
                "exigir mayor velocity de Binance",
                "entrar antes en el movimiento",
            ]
        )

    if avg_net_pnl < 0 and capture_ratio < 0:
        secondary_reasons.append("El edge no es capturable tras costes")
        recommendations.extend(
            [
                "aumentar edge minimo requerido",
                "revisar calculo de external probability",
            ]
        )

    if avg_edge_survival_time_ms > 1000.0 and avg_net_pnl <= 0:
        secondary_reasons.append("El edge persiste pero no genera movimiento explotable")

    if avg_trade_duration > 30.0:
        secondary_reasons.append("Timeout demasiado alto")

    if avg_net_pnl < 0 and avg_entry_latency_ms > 250.0:
        secondary_reasons.append("Entrada tardía o ejecución lenta")

    low_activity_trades = int(trades_by_regime.get("LOW_ACTIVITY", 0))
    if low_activity_trades > 0 and float(pnl_by_regime.get("LOW_ACTIVITY", 0.0)) <= 0.0:
        secondary_reasons.append("El régimen no es favorable")
    if avg_net_pnl < 0 and (low_activity_trades > 0 or (pnl_by_asset and all(float(value) <= 0.0 for value in pnl_by_asset.values()))):
        secondary_reasons.append("El contexto no es favorable para momentum")

    if pnl_by_asset and all(float(value) <= 0.0 for value in pnl_by_asset.values()):
        secondary_reasons.append("El sistema no genera dinero porque el activo seleccionado no tiene movimiento")

    if event_trades > 0 and event_avg_pnl < 0:
        secondary_reasons.append("Los mercados EVENT_DRIVEN no son explotables en este contexto")
        recommendations.extend(
            [
                "reducir peso de EVENT_DRIVEN",
                "priorizar SHORT_TERM o ULTRA_FAST si aparecen",
                "evitar mercados EVENT_DRIVEN temporalmente",
            ]
        )

    return {
        "status": status,
        "primary_reason": primary_reason,
        "secondary_reasons": list(dict.fromkeys(secondary_reasons)),
        "confidence": min(1.0, confidence),
        "recommendations": list(dict.fromkeys(recommendations)),
    }
