"""The members file (``pyantigen.engine.Prediction_members``): its rules, the round trip, and the shapes written before the format existed."""
import copy
import json
import math

import numpy as np
import pytest

from pyantigen.engine import Prediction_members as PM

NAMES, SCALES = ["k", "b"], ["log10", "lin"]


def good():
    return PM.make("profile", NAMES, SCALES, [PM.member(0, {"k": 1.0, "b": -2.0}, dnll=0.0), PM.member(3, {"k": 1.5, "b": 0.0}, "k up", 0.4, param="k", side="up", x_fixed=0.18)],
                   source={"path": "store"}, selection={"level": 1.92}, groups={"stage1": ["k"]})


def test_a_file_comes_back_as_it_was_written_and_leaves_no_temporary_file(tmp_path):
    data = good()
    PM.write(str(tmp_path / "m.json"), data)
    assert PM.read(str(tmp_path / "m.json")) == data
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]
    assert data["provenance"]["pyantigen"]


def edit(path, value):
    def change(d):
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
    return change


@pytest.mark.parametrize("change, message", [
    (edit(["pyantigen_members"], 2), "format 2"),
    (edit(["kind"], "posterior"), "kind"),
    (edit(["kind"], "unknown"), "kind"),                                           # only an old file may be of unknown kind
    (edit(["reduce"], "minmax"), "unknown key"),
    (edit(["scales"], None), "scales"),
    (edit(["scales"], ["log10", "linear"]), "scales"),
    (edit(["names"], ["k", "k"]), "repeated"),
    (edit(["groups"], {"stage1": ["zz"]}), "groups.stage1"),
    (edit(["members"], []), "there are none"),
    (edit(["members", 0, "id"], 5), "member 5"),
    (edit(["members", 0, "role"], "member"), "member 0"),
    (edit(["members", 1, "role"], "optimum"), "member 3"),
    (edit(["members", 1, "id"], 0), "twice"),
    (edit(["members", 1, "id"], True), "whole number"),
    (edit(["members", 1, "values"], {"k": 1.5}), "member 3.*missing.*b"),
    (edit(["members", 1, "values"], {"k": 1.5, "b": 0.0, "c": 1.0}), "member 3.*extra.*c"),
    (edit(["members", 1, "values", "b"], float("nan")), "member 3.*b = nan"),
    (edit(["members", 1, "values", "b"], "1"), "member 3.*b"),
    (edit(["members", 1, "values", "k"], 0.0), "member 3.*log10"),
    (edit(["members", 1, "dnll"], float("nan")), "member 3.*dnll"),
    (edit(["members", 1, "weight"], 0.5), "member 3.*weights"),
    (edit(["members", 1, "param"], "k"), "member 3.*unknown key"),
])
def test_what_is_wrong_is_refused_with_the_member_and_the_field(change, message, tmp_path):
    data = copy.deepcopy(good())
    change(data)
    with pytest.raises(PM.MembersError, match=message):
        PM.validate(data)
    with pytest.raises(PM.MembersError):
        PM.write(str(tmp_path / "m.json"), data)
    assert not list(tmp_path.iterdir())


def test_a_chains_member_has_no_dnll():
    draws = [PM.member(0, {"k": 1.0, "b": 0.0}), PM.member(1, {"k": 2.0, "b": 0.0}, "pair0", step=3000)]
    assert PM.make("chain", NAMES, SCALES, draws)["members"][1]["origin"] == {"step": 3000}
    draws[1]["dnll"] = 4.9
    with pytest.raises(PM.MembersError, match="member 1: a chain member has no dnll"):
        PM.make("chain", NAMES, SCALES, draws)


def test_the_finite_difference_members_are_strict_json(tmp_path):
    from pyantigen.engine import Prediction_ensemble as PE
    p = str(tmp_path / "fd.json")
    PM.write(p, PM.from_records("fd", NAMES, SCALES, PE.fd_members(NAMES, SCALES, [0.0, 1.0], 0.1)))
    def refuse(token):
        raise AssertionError(token)
    data = json.load(open(p), parse_constant=refuse)
    assert len(data["members"]) == 5 and all(m["dnll"] is None for m in data["members"])
    assert data["members"][1]["origin"]["param"] == "k" and data["members"][1]["label"] == "k +"


def legacy(tmp_path, data):
    p = tmp_path / "old.json"
    json.dump(data, open(p, "w"))
    return PM.read(str(p))


V = {"k": 1.0, "b": 0.5}
OLD0 = {"id": 0, "param": "optimum", "side": "", "dnll": 0.0, "verdict": "converged", "values": V}


def test_the_old_profile_shape_is_read_and_the_hooks_view_of_a_member_is_unchanged(tmp_path):
    old = {"id": 1, "param": "k", "side": "up", "x_fixed": 0.1, "dnll": 1.2, "verdict": "not_converged", "values": {"k": 1.3, "b": 0.5}}
    d = legacy(tmp_path, {"store": "/s", "level": 1.92, "names": NAMES, "scales": SCALES, "members": [dict(OLD0, x_fixed=None), old]})
    assert d["kind"] == "profile" and d["source"] == {"store": "/s", "level": 1.92} and d["members"][1]["dnll"] == 1.2
    view = PM.flat(d["members"][1])
    assert {k: view[k] for k in old} == old and PM.flat(d["members"][0])["param"] == "optimum"


def test_the_old_chain_and_cut_shapes_are_read_without_taking_their_dnll_for_a_profiles(tmp_path):
    state = {"id": 1, "param": "pair0", "side": "0", "dnll": 4.97, "verdict": "converged", "state": 3000, "silk_chain": 1, "values": V}
    cut = legacy(tmp_path, {"source": "/c", "agg_source": "/a", "per_chain": 6, "from": 3000, "names": NAMES, "members": [OLD0, state]})
    chain = legacy(tmp_path, {"source": "/c", "seed": 1, "names": NAMES, "members": [OLD0, state]})
    assert (cut["kind"], chain["kind"]) == ("cut", "chain") and cut["scales"] is None
    m = cut["members"][1]
    assert m["dnll"] is None and m["label"] == "pair0" and m["origin"]["dnll_recorded"] == 4.97 and m["origin"]["state"] == 3000 and "param" not in m["origin"]
    with pytest.raises(PM.MembersError, match="kind profile.*kind cut"):
        PM.need(cut, "the check", ("profile",))
    with pytest.raises(PM.MembersError, match="scales"):
        PM.need(cut, "the check", ("cut",))
    PM.write(str(tmp_path / "new.json"), cut)                                       # draws need no scales; a profile's points do
    assert PM.read(str(tmp_path / "new.json")) == cut
    new = PM.with_optimum(cut, {"k": 9.0, "b": 1.0})
    assert new["members"][0]["values"] == {"k": 9.0, "b": 1.0} and new["members"][0]["origin"]["replaces"] == V and new["members"][1:] == cut["members"][1:]
    with pytest.raises(PM.MembersError, match="missing.*b"):
        PM.with_optimum(cut, {"k": 9.0})
    with pytest.raises(PM.MembersError, match="only draws"):
        PM.with_optimum(good(), V)


def test_old_finite_differences_nameless_and_optimumless_files(tmp_path):
    fd = legacy(tmp_path, {"delta": 0.01, "names": NAMES, "scales": SCALES, "members": [dict(OLD0, x_fixed=None), dict(OLD0, id=1, param="k", side="+", x_fixed=0.01, dnll=math.nan, verdict="fd")]})
    assert fd["kind"] == "fd" and fd["members"][1]["dnll"] is None
    nameless = legacy(tmp_path, {"members": [OLD0, dict(OLD0, id=1, param="k", side="up", x_fixed=0.1, dnll=1.0)]})
    assert nameless["kind"] == "profile" and nameless["names"] == ["k", "b"] and nameless["scales"] is None
    with pytest.raises(PM.MembersError, match="old.json.*first member is not the optimum"):
        legacy(tmp_path, {"names": NAMES, "scales": SCALES, "members": [dict(OLD0, id=10000, param="ppl:gad")]})


def test_evenly_spaced_states():
    assert PM.select_evenly(5000, 3000, 6).tolist() == [3000, 3400, 3800, 4199, 4599, 4999]
    for n, start, count in ((10, 10, 1), (10, -1, 2), (10, 0, 0), (10, 8, 3)):
        with pytest.raises(ValueError):
            PM.select_evenly(n, start, count)


def test_the_hash_of_a_source_follows_its_content(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    h = PM.file_sha256(str(a), str(b))
    assert h == PM.file_sha256(str(a), str(b)) != PM.file_sha256(str(b), str(a))
    assert len(h) == 64 and np.all([c in "0123456789abcdef" for c in h])
