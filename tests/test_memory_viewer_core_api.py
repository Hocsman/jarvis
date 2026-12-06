"""Tests for the memory viewer's core HTTP API.

The core is the one memory artefact designed to be read and corrected by
the person it describes, and until now it was the only one with no way
to see it short of opening a terminal. These cover what the tab needs:
read both files, show what is believed against what was retired, and
save an edit back without the app taking ownership of the text.
"""

from __future__ import annotations

import pytest

try:
    import flask  # noqa: F401

    _HAS_FLASK = True
except ImportError:
    _HAS_FLASK = False

from src.jarvis.memory.core import SECTION_PROFILE, SECTION_RULES, MemoryCore


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_FLASK, reason="Flask not available")
class TestCoreApi:

    @pytest.fixture(autouse=True)
    def setup_app(self, tmp_path):
        from src.desktop_app import memory_viewer

        self.core = MemoryCore(tmp_path / "yuba")
        memory_viewer._core = self.core

        memory_viewer.app.config["TESTING"] = True
        self.client = memory_viewer.app.test_client()
        self.auth = {"X-Jarvis-Token": memory_viewer.get_launch_token()}
        yield
        memory_viewer._core = None

    # ── Reading ──────────────────────────────────────────────────────

    def test_an_empty_core_reads_as_empty_sections(self):
        data = self.client.get("/api/core").get_json()

        assert data["profile"]["entries"] == []
        assert data["rules"]["entries"] == []

    def test_the_path_is_shown_so_it_can_be_found_outside_the_app(self):
        data = self.client.get("/api/core").get_json()

        assert data["profile"]["path"].endswith("profil.md")
        assert data["rules"]["path"].endswith("regles.md")

    def test_entries_come_back_with_what_the_user_needs_to_judge_them(self):
        self.core.remember(SECTION_PROFILE, "Il vit à Lyon.", on_date="2026-07-20")

        entry = self.client.get("/api/core").get_json()["profile"]["entries"][0]

        assert entry["text"] == "Il vit à Lyon."
        assert entry["date"] == "2026-07-20"
        assert entry["source"] == "dit"
        assert entry["retired"] is False

    def test_a_retired_entry_is_returned_and_marked_as_such(self):
        self.core.remember(SECTION_PROFILE, "Il vit à Paris.", on_date="2026-07-18")
        self.core.retire(
            SECTION_PROFILE, "Il vit à Paris.", on_date="2026-07-20", reason="corrigé",
        )

        entry = self.client.get("/api/core").get_json()["profile"]["entries"][0]

        assert entry["retired"] is True
        assert entry["retired_on"] == "2026-07-20"

    def test_the_raw_text_is_returned_so_it_can_be_edited_as_a_file(self):
        self.core.remember(SECTION_PROFILE, "Il vit à Lyon.", on_date="2026-07-20")

        raw = self.client.get("/api/core").get_json()["profile"]["raw"]

        assert "Il vit à Lyon." in raw
        assert raw.lstrip().startswith("#")

    def test_rules_and_profile_stay_separate(self):
        self.core.remember(SECTION_PROFILE, "Il vit à Lyon.")
        self.core.remember(SECTION_RULES, "Toujours répondre en français.")

        data = self.client.get("/api/core").get_json()

        assert [e["text"] for e in data["profile"]["entries"]] == ["Il vit à Lyon."]
        assert [e["text"] for e in data["rules"]["entries"]] == [
            "Toujours répondre en français.",
        ]

    # ── Saving ───────────────────────────────────────────────────────

    def test_an_edit_is_written_through_to_the_file(self):
        body = "# Profil\n\n- 2026-07-20 · dit : Il vit à Lyon.\n"

        resp = self.client.put("/api/core/profile", json={"raw": body}, headers=self.auth)

        assert resp.status_code == 200
        assert [e.text for e in self.core.active(SECTION_PROFILE)] == ["Il vit à Lyon."]

    def test_the_text_is_saved_exactly_as_written(self):
        """The file belongs to the user. Reformatting their prose, or
        dropping a line the parser does not recognise, would make the app
        an unreliable place to edit it."""
        body = "# Mon profil\n\nUne note en prose.\n\n- Il déteste le lundi.\n"

        self.client.put("/api/core/profile", json={"raw": body}, headers=self.auth)

        assert self.core.path_for(SECTION_PROFILE).read_text(encoding="utf-8") == body

    def test_an_edit_can_retire_an_entry_by_striking_it_through(self):
        self.core.remember(SECTION_PROFILE, "Il vit à Paris.", on_date="2026-07-18")
        raw = self.client.get("/api/core").get_json()["profile"]["raw"]

        self.client.put(
            "/api/core/profile",
            json={"raw": raw.replace(
                "- 2026-07-18 · dit : Il vit à Paris.",
                "- ~~2026-07-18 · dit : Il vit à Paris.~~",
            )},
            headers=self.auth,
        )

        assert self.core.active(SECTION_PROFILE) == []

    def test_an_unknown_section_is_refused(self):
        resp = self.client.put("/api/core/banana", json={"raw": "- x\n"}, headers=self.auth)

        assert resp.status_code == 404

    def test_a_save_with_no_body_is_refused(self):
        resp = self.client.put("/api/core/profile", json={}, headers=self.auth)

        assert resp.status_code == 400

    def test_a_refused_save_leaves_the_file_untouched(self):
        self.core.remember(SECTION_PROFILE, "Il vit à Lyon.", on_date="2026-07-20")
        before = self.core.path_for(SECTION_PROFILE).read_text(encoding="utf-8")

        self.client.put("/api/core/profile", json={}, headers=self.auth)

        assert self.core.path_for(SECTION_PROFILE).read_text(encoding="utf-8") == before

    def test_saving_reports_back_what_is_now_believed(self):
        body = "# Profil\n\n- 2026-07-20 · dit : Il vit à Lyon.\n"

        data = self.client.put("/api/core/profile", json={"raw": body}, headers=self.auth).get_json()

        assert [e["text"] for e in data["entries"]] == ["Il vit à Lyon."]


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_FLASK, reason="Flask not available")
class TestKnowledgeTabHidesInertBranches:
    """The graph's user and directives branches were handed over to the
    core and are no longer written or read. Showing them in a tab that
    says its contents reach every reply invites the user to correct a
    line that nothing will ever consult."""

    @pytest.fixture(autouse=True)
    def setup_app(self, tmp_path):
        from src.desktop_app import memory_viewer
        from src.jarvis.memory.graph import GraphMemoryStore

        self.store = GraphMemoryStore(str(tmp_path / "test.db"))
        memory_viewer._graph_store = self.store
        memory_viewer.app.config["TESTING"] = True
        self.client = memory_viewer.app.test_client()
        self.auth = {"X-Jarvis-Token": memory_viewer.get_launch_token()}
        yield
        self.store.close()
        memory_viewer._graph_store = None

    def _branch_names(self, query=""):
        tree = self.client.get(f"/api/graph/tree{query}").get_json()
        return [child["node"]["id"] for child in tree.get("children", [])]

    def test_an_emptied_user_branch_is_not_shown(self):
        assert "user" not in self._branch_names()
        assert "directives" not in self._branch_names()

    def test_the_world_branch_is_always_shown(self):
        assert "world" in self._branch_names()

    def test_a_branch_still_holding_something_stays_visible(self):
        """Until the daemon next starts and hands it over, that content is
        the only copy. Hiding it would be losing it from view."""
        self.store.update_node("user", data="Le nom de l'utilisateur est Hocine.")

        assert "user" in self._branch_names()

    def test_content_nested_under_the_branch_also_keeps_it_visible(self):
        self.store.create_node(
            name="Identity", description="Who", data="Il vit à Lyon.", parent_id="user",
        )

        assert "user" in self._branch_names()

    # The canvas beside the tree is fed by its own route. It has to leave
    # out the same branches, or the picture contradicts the list next to it.

    def _canvas(self, query=""):
        data = self.client.get(f"/api/graph/nodes{query}").get_json()
        ids = {node["id"] for node in data["nodes"]}
        edges = {(edge["source"], edge["target"]) for edge in data["edges"]}
        return ids, edges

    def _canvas_branch_names(self, query=""):
        _, edges = self._canvas(query)
        return {target for source, target in edges if source == "root"}

    def test_the_canvas_leaves_out_the_emptied_branches(self):
        ids, edges = self._canvas()

        assert "user" not in ids
        assert "directives" not in ids
        assert {"root", "world"} <= ids
        assert ("root", "world") in edges

    def test_the_canvas_draws_no_edge_to_a_node_it_left_out(self):
        self.store.create_node(name="Empty", description="Nothing yet", parent_id="directives")

        ids, edges = self._canvas()

        for source, target in edges:
            assert source in ids
            assert target in ids

    def test_an_empty_node_under_an_emptied_branch_goes_with_it(self):
        child = self.store.create_node(name="Empty", description="Nothing yet", parent_id="user")

        ids, edges = self._canvas()

        assert "user" not in ids
        assert child.id not in ids
        assert not any(child.id in edge or "user" in edge for edge in edges)

    def test_the_canvas_keeps_a_branch_still_holding_something(self):
        self.store.update_node("user", data="Il préfère le thé vert au café.")

        ids, edges = self._canvas()

        assert "user" in ids
        assert ("root", "user") in edges
        assert "directives" not in ids

    def test_content_nested_under_the_branch_keeps_it_on_the_canvas(self):
        child = self.store.create_node(
            name="Routine", description="Mornings", data="Il marche une heure le matin.",
            parent_id="directives",
        )

        ids, edges = self._canvas()

        assert {"directives", child.id} <= ids
        assert ("root", "directives") in edges
        assert ("directives", child.id) in edges

    def test_the_canvas_and_the_tree_show_the_same_branches(self):
        assert self._canvas_branch_names() == set(self._branch_names())

        self.store.update_node("directives", data="Il collectionne les cartes postales anciennes.")

        assert self._canvas_branch_names() == set(self._branch_names())

    @pytest.mark.parametrize("max_depth", [1, 2, 3, 20])
    def test_the_canvas_and_the_tree_judge_a_branch_on_the_same_nodes(self, max_depth):
        """Both views read the graph to the depth asked for, and judge a
        branch only on what that depth reaches. Text three levels below
        the root is in reach from a depth of 3: below it both views hide
        the branch, from it both show it."""
        middle = self.store.create_node(name="Middle", description="Empty", parent_id="user")
        self.store.create_node(
            name="Deep", description="Holds text", data="Il range ses livres par couleur.",
            parent_id=middle.id,
        )
        query = f"?max_depth={max_depth}"

        canvas = self._canvas_branch_names(query)

        assert canvas == set(self._branch_names(query))
        assert ("user" in canvas) == (max_depth >= 3)

    def test_a_superseded_branch_moved_off_the_root_is_left_as_it_is(self):
        """Only the root's own children are hidden. Moved under another
        node, the branch is an ordinary node in both views."""
        self.store.update_node("user", parent_id="world")

        ids, edges = self._canvas()
        tree = self.client.get("/api/graph/tree").get_json()
        world = next(c for c in tree["children"] if c["node"]["id"] == "world")

        assert "user" in ids
        assert ("world", "user") in edges
        assert "user" in [c["node"]["id"] for c in world["children"]]

    def test_a_branch_asked_for_by_its_id_is_still_drawn(self):
        """Only the view from the root hides them, as the tree route does."""
        ids, _ = self._canvas("?root=user")

        assert ids == {"user"}

    # Root's detail panel and the node badge are part of the same tab: they
    # must not list or count what the tree and the canvas leave out.

    def _root_panel_children(self):
        resp = self.client.get("/api/graph/node/root", headers=self.auth)
        assert resp.status_code == 200
        return {child["id"] for child in resp.get_json()["children"]}

    def _badge(self):
        return self.client.get("/api/graph/stats").get_json()["total_nodes"]

    def test_roots_panel_leaves_out_the_emptied_branches(self):
        assert self._root_panel_children() == {"world"}

    def test_roots_panel_lists_a_branch_still_holding_something(self):
        self.store.update_node("user", data="Il préfère le thé vert au café.")

        assert self._root_panel_children() == {"user", "world"}

    def test_roots_panel_lists_the_same_branches_as_the_tree(self):
        self.store.create_node(
            name="Routine", description="Mornings", data="Il marche une heure le matin.",
            parent_id="directives",
        )
        self.store.create_node(name="Empty", description="Nothing yet", parent_id="user")

        assert self._root_panel_children() == set(self._branch_names())

    def test_a_hidden_branch_opened_by_its_id_still_shows_its_details(self):
        """Only Root's children are filtered: the branch itself, opened by
        its id, lists its own empty children as they are."""
        child = self.store.create_node(name="Empty", description="Nothing yet", parent_id="user")

        resp = self.client.get("/api/graph/node/user", headers=self.auth)

        assert resp.status_code == 200
        assert resp.get_json()["node"]["id"] == "user"
        assert [c["id"] for c in resp.get_json()["children"]] == [child.id]

    @pytest.mark.parametrize("text_depth, shown", [(10, True), (11, False)])
    def test_roots_panel_and_the_badge_judge_at_the_depth_the_page_reads(self, text_depth, shown):
        """They take no depth, so they judge at the page's ten levels and
        agree with the tree and the canvas. Text at the eleventh level is
        out of reach: the branch is hidden, but that node is still stored,
        and the badge, which counts stored nodes, still counts it."""
        parent = "user"
        for level in range(2, text_depth):
            parent = self.store.create_node(
                name=f"Level {level}", description="Empty", parent_id=parent,
            ).id
        self.store.create_node(
            name="Deep", description="Holds text", data="Il range ses livres par couleur.",
            parent_id=parent,
        )

        ids, _ = self._canvas()
        panel = self._root_panel_children()

        assert panel == set(self._branch_names())
        assert ("user" in panel) == shown
        assert self._badge() == len(ids) + (0 if shown else 1)

    def test_the_page_asks_for_no_depth_of_its_own(self):
        """The routes' default is the depth the panel and the badge judge
        at. A depth written into the page could drift from it unseen."""
        script = self.client.get("/viewer.js").get_data(as_text=True)

        assert "fetch('/api/graph/tree')" in script
        assert "fetch('/api/graph/nodes')" in script
        assert "max_depth" not in script

    def test_the_badge_leaves_out_the_nodes_of_a_hidden_branch(self):
        self.store.create_node(name="Empty", description="Nothing yet", parent_id="user")
        self.store.create_node(
            name="Rivers", description="Looked up", data="La Loire se jette dans l'Atlantique.",
            parent_id="world",
        )

        ids, _ = self._canvas()

        assert self._badge() == len(ids)

    def test_the_badge_counts_a_branch_once_it_holds_something(self):
        before = self._badge()

        self.store.update_node("directives", data="Il collectionne les cartes postales anciennes.")

        assert self._badge() == before + 1


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_FLASK, reason="Flask not available")
class TestActivityApi:
    """The ledger has to be readable, or it is just a table nobody opens.

    What it must never expose is the same thing it never stores: what a
    tool returned. The tab shows actions, not their contents."""

    @pytest.fixture(autouse=True)
    def setup_app(self, tmp_path):
        from src.desktop_app import memory_viewer
        from src.jarvis.memory.db import Database

        self.db = Database(str(tmp_path / "test.db"), sqlite_vss_path=None)
        memory_viewer._activity_db = self.db
        memory_viewer.app.config["TESTING"] = True
        self.client = memory_viewer.app.test_client()
        self.auth = {"X-Jarvis-Token": memory_viewer.get_launch_token()}
        yield
        self.db.close()
        memory_viewer._activity_db = None

    def _record(self, **kw):
        payload = dict(
            tool="webSearch", args={"query": "météo"}, risk="lecture",
            verdict="libre", outcome="ok", duration_ms=12, origin="chat",
            query="quel temps fait-il",
        )
        payload.update(kw)
        self.db.record_action(**payload)

    def test_an_empty_ledger_reads_as_no_actions(self):
        assert self.client.get("/api/activity").get_json()["actions"] == []

    def test_a_recorded_call_comes_back(self):
        self._record()

        actions = self.client.get("/api/activity").get_json()["actions"]

        assert actions[0]["tool"] == "webSearch"
        assert actions[0]["verdict"] == "libre"

    def test_a_refusal_is_visible(self):
        self._record(tool="localFiles", verdict="demande", outcome="refusé")

        actions = self.client.get("/api/activity").get_json()["actions"]

        assert actions[0]["outcome"] == "refusé"

    def test_the_user_can_clear_the_ledger(self):
        self._record()

        resp = self.client.delete("/api/activity", headers=self.auth)

        assert resp.status_code == 200
        assert self.db.recent_actions() == []
