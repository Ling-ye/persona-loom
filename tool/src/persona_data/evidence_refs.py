"""Resolve identifiers actually present in evidence, without inventing support."""


def resolve_evidence_ids(ids, cards, allowed=None):
    visible={k:v for k,v in cards.items() if allowed is None or k in allowed}
    resolved=[]
    bindings=[]
    for reference in ids:
        if reference in visible:
            matches=[reference]
            kind='card'
        else:
            matches=[k for k,c in visible.items() if any(
                w.get('evidence_id')==reference for w in c.get('source_witnesses',[]))]
            kind='source_witness'
        if not matches:
            raise ValueError('Unknown or unavailable evidence reference: '+str(reference))
        for key in matches:
            if key not in resolved:
                resolved.append(key)
        bindings.append({'requested_id':reference,'card_ids':matches,'kind':kind})
    return resolved,bindings


def bind_literal_fragments(response, quotation):
    """Bind one quote or ordered newline-separated literal fragments to offsets."""
    if not quotation or not quotation.strip():
        raise ValueError('Empty response quotation')
    if quotation in response:
        start=response.index(quotation)
        return [{'start':start,'end':start+len(quotation),'text':quotation}]
    parts=[p.strip() for p in quotation.splitlines() if p.strip()]
    if len(parts)<2:
        raise ValueError('Quotation is absent from the response')
    spans=[]
    cursor=0
    for part in parts:
        start=response.find(part,cursor)
        if start<0:
            raise ValueError('Quotation fragment is absent or out of order')
        cursor=start+len(part)
        spans.append({'start':start,'end':cursor,'text':part})
    return spans
