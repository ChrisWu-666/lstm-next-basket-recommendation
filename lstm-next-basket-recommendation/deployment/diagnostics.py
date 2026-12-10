"""Input observability for the archived two-stage model.

All statistics use prior order histories only, never a held-out target.
"""
from collections import Counter


def history_diagnostics(baskets, mapping, max_history_baskets=5, basket_width=20):
    recent = baskets[-max_history_baskets:]
    clipped = [basket[-basket_width:] for basket in recent]
    events = [item for basket in clipped for item in basket]
    known = [item for item in events if item in mapping]
    distinct = set(known)
    return {
        'history_basket_count': len(baskets),
        'used_history_basket_count': len(recent),
        'used_product_events': len(events),
        'known_product_events': len(known),
        'known_product_event_fraction': round(len(known) / len(events), 4) if events else 0.0,
        'known_unique_products': len(distinct),
        'cold_start_fallback': not bool(distinct),
        'note': ('No recognized historical items: recommendations rely on global '
                 'popular items only.' if not distinct else
                 'Recommendations use a mix of recognized history and global popularity.'),
    }
