"""Exercise the public raw-image route and compare against cached gallery scores."""
from prepare import OUT, CFG, REVISION, write_json
import json
import numpy as np
import torch
from evaluate import load_checkpoint
from model import inputs, score
from refine import EXTRA, adjusted, terms
from retrieve import rank_images
from search import frozen_weights, get_bank, initialize


@torch.inference_mode()
def main():
    initialize()
    frozen=frozen_weights()
    rows,bank=get_bank("val",frozen)
    first=json.loads((OUT/"selection_lock.json").read_text())
    second=json.loads((EXTRA/"selection_lock.json").read_text())
    families=[first["nominated"],second["nominated"],"both_lora","shortlist_axes","whole_frame","sections"]
    verify=[]
    for i,family in enumerate(dict.fromkeys(families)):
        index=(19+83*i)%len(rows)
        row=rows.iloc[index]
        model,support,pack=load_checkpoint(family,42,frozen)
        prepared=inputs(bank,pack["spec"])
        if family in second["configs"]:
            base,axes=terms(model,prepared,support)
            expected=adjusted(base,axes,pack["spec"]).cpu().numpy()[index]
        else:
            expected=score(model,prepared,support).cpu().numpy()[index]
        actual=rank_images(row.frontal_path,row.lateral_path,family,42,"val")
        aligned=actual.set_index("uid").loc[rows.uid,"score"].to_numpy()
        delta=float(np.max(np.abs(expected-aligned)))
        # Stored prefix tokens are FP16. Compare all 507 scores, with a tight FP32/FP16 tolerance.
        assert delta < 1.5e-4, (family,delta)
        perm=np.random.default_rng(2026).permutation(len(rows))
        top=str(rows.uid.iloc[perm[expected[perm].argmax()]])
        match=top==actual.uid.iloc[0]
        verify.append(dict(family=family,query_uid=row.uid,top1_equal=bool(match),max_abs_score_delta=delta,
                           gallery=len(rows),top1_uid=actual.uid.iloc[0]))
        assert match or np.sort(expected)[-1]-np.sort(expected)[-2]<2*delta
    write_json(OUT/"validation/raw_image_checks.json",verify)
    print(verify,flush=True)


if __name__=="__main__":
    main()
