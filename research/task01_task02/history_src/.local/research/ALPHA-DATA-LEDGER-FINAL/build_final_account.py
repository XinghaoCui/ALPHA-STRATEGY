"""Derive the independent final engine from the frozen Phase 2 account."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/"ALPHA-DATA-LEDGER-REFINE-PHASE2/phase2_account.py"


def build():
    code=SOURCE.read_text(encoding="utf-8")

    def replace(old,new):
        nonlocal code
        assert code.count(old)==1
        code=code.replace(old,new)

    replace("from events import Settlement","from final_settlement import FinalSettlement")
    replace("w5, out, limit=None","w5, out, vendor, limit=None")
    replace("events=Settlement(path,dates)","events=FinalSettlement(path,dates,vendor)")
    replace("                settlement=events.pay(day)\n                cash+=settlement\n","")
    replace("                val=position.sum(axis=0)*marks\n",
            """                settlement=events.pay_and_release_at_close(day)
                cash+=settlement
                loan_margin=.15*events.loan_basis
                val=position.sum(axis=0)*marks
""")
    replace("post_delist_borrow=post_borrow,retired_short_collateral=events.loan_basis,",
            "post_delist_borrow=post_borrow,retired_short_collateral=events.loan_basis,\n"
            "                                 released_borrow_basis=events.released_basis,")
    p=HERE/"final_account.py"
    if not p.exists() or p.read_text(encoding="utf-8")!=code:
        p.write_text(code,encoding="utf-8")


if __name__=="__main__":
    build()
