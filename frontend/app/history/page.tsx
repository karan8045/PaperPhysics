"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowRight,
  Download,
  Edit3,
  History,
  Loader2,
  RefreshCw,
  Search,
  Trash2,
} from "lucide-react";
import { api, ApiError } from "@/lib/api";
import { getSystemMeta, SYSTEM_LIST } from "@/lib/systems";
import { useLabStore } from "@/stores/useLabStore";
import type { ActiveSystemType, ExperimentRecord } from "@/types/paperphysics";

export default function HistoryPage() {
  const router = useRouter();
  const loadExperimentPayload = useLabStore((s) => s.loadExperimentPayload);

  const [items, setItems] = useState<ExperimentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [filterSystem, setFilterSystem] = useState<string>("all");

  const [editing, setEditing] = useState<ExperimentRecord | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [editNotes, setEditNotes] = useState("");
  const [savingEdit, setSavingEdit] = useState(false);

  const fetchList = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await api.listExperiments();
      setItems(list);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load experiment history.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchList();
  }, [fetchList]);

  const filtered = useMemo(() => {
    return items.filter((item) => {
      if (filterSystem !== "all" && item.system_type !== filterSystem) return false;
      const q = search.trim().toLowerCase();
      if (!q) return true;
      return (
        item.title.toLowerCase().includes(q) ||
        item.notes.toLowerCase().includes(q) ||
        item.system_type.toLowerCase().includes(q)
      );
    });
  }, [items, search, filterSystem]);

  const handleLoad = (rec: ExperimentRecord) => {
    const validType: ActiveSystemType =
      SYSTEM_LIST.some((s) => s.id === rec.system_type)
        ? (rec.system_type as ActiveSystemType)
        : "simple_pendulum";
    loadExperimentPayload({
      id: rec.id,
      title: rec.title,
      description: rec.description,
      notes: rec.notes,
      systemType: validType,
      parameters: rec.parameters,
      solver: rec.solver,
    });
    router.push("/workspace");
  };

  const handleDelete = async (rec: ExperimentRecord) => {
    if (!window.confirm(`Delete "${rec.title}" permanently from SQLite?`)) return;
    try {
      await api.deleteExperiment(rec.id);
      setItems((prev) => prev.filter((x) => x.id !== rec.id));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Delete failed.");
    }
  };

  const openEdit = (rec: ExperimentRecord) => {
    setEditing(rec);
    setEditTitle(rec.title);
    setEditNotes(rec.notes || "");
  };

  const saveEdit = async () => {
    if (!editing) return;
    setSavingEdit(true);
    try {
      const updated = await api.updateExperiment(editing.id, {
        title: editTitle.trim() || editing.title,
        notes: editNotes,
      });
      setItems((prev) => prev.map((x) => (x.id === updated.id ? updated : x)));
      setEditing(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Update failed.");
    } finally {
      setSavingEdit(false);
    }
  };

  const exportJson = (rec: ExperimentRecord) => {
    const blob = new Blob([JSON.stringify(rec, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${rec.title.toLowerCase().replace(/[^a-z0-9]+/g, "-") || "experiment"}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  return (
    <div className="mx-auto max-w-[1320px] px-4 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
            Local SQLite Archive
          </p>
          <h1 className="mt-1 text-3xl font-semibold tracking-tight">Experiment History</h1>
          <p className="mt-1 text-sm text-lab-muted">
            Saved experiments persist locally in SQLite with parameters, solver configurations, and lab notes.
          </p>
        </div>
        <button type="button" onClick={fetchList} className="lab-btn-secondary text-xs">
          <RefreshCw className="h-3.5 w-3.5" /> Refresh
        </button>
      </div>

      {/* Filters */}
      <div className="lab-panel p-3 flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-lab-muted" />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by title, notes, or system..."
            className="lab-input pl-9 text-sm"
          />
        </div>
        <select
          aria-label="Filter by system"
          value={filterSystem}
          onChange={(e) => setFilterSystem(e.target.value)}
          className="lab-input w-auto min-w-[190px] text-sm"
        >
          <option value="all">All Physical Systems</option>
          {SYSTEM_LIST.map((s) => (
            <option key={s.id} value={s.id}>
              {s.name}
            </option>
          ))}
        </select>
      </div>

      {error && (
        <div className="rounded-xl border border-lab-gold/40 bg-lab-gold-soft p-4 text-sm text-lab-gold">
          {error}
        </div>
      )}

      {loading ? (
        <div className="lab-panel p-12 flex items-center justify-center gap-2 font-mono text-sm text-lab-muted">
          <Loader2 className="h-4 w-4 animate-spin text-lab-accent" /> Loading saved experiments...
        </div>
      ) : filtered.length === 0 ? (
        <div className="lab-panel p-12 text-center space-y-2">
          <History className="mx-auto h-7 w-7 text-lab-muted" />
          <p className="text-sm font-medium text-lab-text">No saved experiments found</p>
          <p className="text-xs text-lab-muted">
            Open the Workspace, configure a system, and click <strong>Save</strong> to store it here.
          </p>
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {filtered.map((rec) => {
            const meta = getSystemMeta(rec.system_type);
            return (
              <div key={rec.id} className="lab-panel p-4 flex flex-col gap-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <span className="lab-badge bg-lab-secondary font-mono text-[10px] text-lab-accent">
                      {meta.shortName}
                    </span>
                    <h2 className="mt-1.5 text-base font-semibold text-lab-text line-clamp-1">
                      {rec.title}
                    </h2>
                  </div>
                  <span className="font-mono text-[10px] text-lab-muted shrink-0">
                    {rec.solver?.method || "rk4"}
                  </span>
                </div>

                {rec.notes ? (
                  <p className="text-xs text-lab-muted line-clamp-2">{rec.notes}</p>
                ) : (
                  <p className="text-xs italic text-lab-muted/70">No lab notes added.</p>
                )}

                <div className="font-mono text-[10px] text-lab-muted">
                  Updated {new Date(rec.updated_at || rec.created_at).toLocaleString()}
                </div>

                <div className="mt-auto flex items-center gap-1.5 border-t border-lab-border pt-3">
                  <button
                    type="button"
                    onClick={() => handleLoad(rec)}
                    className="lab-btn-primary py-1.5 px-3 text-xs flex-1"
                  >
                    Load <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => openEdit(rec)}
                    title="Rename / edit notes"
                    className="lab-btn-secondary p-1.5"
                  >
                    <Edit3 className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => exportJson(rec)}
                    title="Export JSON"
                    className="lab-btn-secondary p-1.5"
                  >
                    <Download className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDelete(rec)}
                    title="Delete experiment"
                    className="lab-btn-secondary p-1.5 hover:text-lab-danger"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Rename / Notes modal */}
      {editing && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm">
          <div className="lab-panel w-full max-w-md p-5 space-y-4 shadow-panel">
            <h3 className="text-base font-semibold">Edit Experiment</h3>
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-lab-muted">Title</label>
              <input value={editTitle} onChange={(e) => setEditTitle(e.target.value)} className="lab-input" />
            </div>
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-lab-muted">Notes</label>
              <textarea
                rows={4}
                value={editNotes}
                onChange={(e) => setEditNotes(e.target.value)}
                className="lab-input text-xs"
              />
            </div>
            <div className="flex justify-end gap-2">
              <button type="button" onClick={() => setEditing(null)} className="lab-btn-secondary text-xs">
                Cancel
              </button>
              <button type="button" onClick={saveEdit} disabled={savingEdit} className="lab-btn-primary text-xs">
                {savingEdit ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : "Save Changes"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
