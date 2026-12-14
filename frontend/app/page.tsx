"use client";

import { useGlass } from "./glass";
import { Fragment, useEffect, useRef, useState } from "react";
import {
  ArrowUpFromLine,
  CircleHelp,
  X,
  ScanLine,
  Film,
  Upload,
  LoaderCircle,
  CircleCheck,
  ListVideo,
  RefreshCw,
  Play,
  Sparkles,
  Clock3,
} from "lucide-react";

type Issue = {
  timestamp: number;
  severity: "critical" | "minor";
  category: string;
  description: string;
};
type Result = {
  issues: Issue[];
  priority_indices: number[];
  evidence_seconds: number[][];
  disputed_indices: number[];
  cost_usd: number;
  elapsed_seconds: number;
  model: string;
  warnings: string[];
  transcript_segments: number;
};
const api = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
const hostedReview = api.startsWith("https://");
const audioPrerollSeconds = 0.45;
const categories: Record<string, string> = {
  character_consistency: "Character consistency",
  continuity: "Continuity",
  visual_defects: "Visual defects",
  story: "Story",
  audio: "Audio",
};

function timecode(seconds: number, digits = 1) {
  const scale = 10 ** digits;
  const t = Math.floor(seconds * scale);
  return (
    String(Math.floor(t / (60 * scale))).padStart(2, "0") +
    ":" +
    String(Math.floor(t / scale) % 60).padStart(2, "0") +
    "." +
    String(t % scale).padStart(digits, "0")
  );
}

export default function Home() {
  const picker = useRef<HTMLInputElement>(null);
  const player = useRef<HTMLVideoElement>(null);
  const help = useRef<HTMLDialogElement>(null);
  const [clip, setClip] = useState<{ file: File; url: string } | null>(null);
  useGlass(Boolean(clip));
  const [ready, setReady] = useState(false);
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState("");
  const [accessCode, setAccessCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [result, setResult] = useState<Result | null>(null);
  const [active, setActive] = useState(-1);
  const [selectedTime, setSelectedTime] = useState(0);
  const [showAll, setShowAll] = useState(true);
  const priority = result?.priority_indices ?? [];
  const hasMore =
    result && priority.length > 0 && priority.length < result.issues.length;

  useEffect(
    () => () => {
      if (clip) URL.revokeObjectURL(clip.url);
    },
    [clip],
  );
  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  function select(file?: File) {
    if (busy) return;
    setError("");
    setDrag(false);
    if (
      file &&
      (!/\.(mp4|mov|webm)$/i.test(file.name) ||
        !file.size ||
        file.size > 256 * 1024 * 1024)
    ) {
      setError("Choose a nonempty MP4, MOV or WebM file up to 256 MiB.");
      return;
    }
    setResult(null);
    setReady(false);
    setActive(-1);
    setClip(file ? { file, url: URL.createObjectURL(file) } : null);
  }

  async function review() {
    if (!clip || !ready || busy) return;
    setSeconds(0);
    setBusy(true);
    setError("");
    setActive(-1);
    setResult(null);
    try {
      const res = await fetch(api + "/review", {
        method: "POST",
        body: clip.file,
        headers: {
          "Content-Type": "application/octet-stream",
          ...(accessCode.trim() ? { "X-Review-Code": accessCode.trim() } : {}),
        },
        signal: AbortSignal.timeout(600000),
      });
      const data = await res.json();
      if (!res.ok) {
        setError(
          typeof data.detail === "string"
            ? data.detail
            : "Review failed. Try again.",
        );
        return;
      }
      setShowAll(true);
      setResult(data);
    } catch {
      setError(
        "Review interrupted. Check that the API is running and try again.",
      );
    } finally {
      setBusy(false);
    }
  }

  function seek(timestamp: number, i: number, preroll = 0) {
    const video = player.current;
    if (!video) return;
    video.pause();
    video.currentTime = Math.max(0, timestamp - preroll);
    setActive(i);
    setSelectedTime(timestamp);
    if (window.innerWidth < 760) video.scrollIntoView({ block: "center" });
  }

  return (
    <>
      <header>
        <div className="brand">
          <img src="/foxelli.png" alt="Foxelli" />
          <span>Episode Reviewer</span>
        </div>
        <button
          className="round glass"
          aria-label="How it works"
          onClick={() => help.current?.showModal()}
        >
          <CircleHelp size={20} />
        </button>
      </header>
      <input
        type="file"
        accept=".mp4,.mov,.webm"
        hidden
        ref={picker}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) select(f);
          e.target.value = "";
        }}
      />
      {!clip ? (
        <main className="welcome">
          <h1>Review an episode</h1>
          <p>
            Check your cut for visual defects, story gaps and pacing.
          </p>
          <section
            className={"drop glass" + (drag ? " dragging" : "")}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node))
                setDrag(false);
            }}
            onDrop={(e) => {
              e.preventDefault();
              select(e.dataTransfer.files[0]);
            }}
          >
            <div className="tiles" aria-hidden="true">
              <div />
              <div />
              <div>
                <Play size={38} fill="white" strokeWidth={1} />
              </div>
            </div>
            <h2>{drag ? "Release to preview" : "Drop your video here"}</h2>
            <div className="formats">
              MP4, MOV or WebM · Up to 256 MiB · 10 min
            </div>
            <button className="primary" onClick={() => picker.current?.click()}>
              <ArrowUpFromLine size={19} /> Choose video
            </button>
          </section>
          {error && <p role="alert">{error}</p>}
        </main>
      ) : (
        <main className="workspace">
          <div className="row file">
            <Film size={22} />
            <h1>{clip.file.name}</h1>
            <button
              className="glass secondary"
              disabled={busy}
              onClick={() => select()}
            >
              <Upload size={16} />
              Change video
            </button>
          </div>
          <div className="columns">
            <section className="glass view">
              <video
                key={clip.url}
                ref={player}
                src={clip.url}
                controls
                playsInline
                preload="auto"
                onLoadedMetadata={(e) => {
                  if (
                    !Number.isFinite(e.currentTarget.duration) ||
                    e.currentTarget.duration > 600.001
                  ) {
                    setError("Choose a video no longer than 10 minutes.");
                    return;
                  }
                  setReady(true);
                }}
                onError={() => {
                  setError(
                    "Your browser couldn’t play this video. Try an H.264 MP4.",
                  );
                  setReady(false);
                }}
              />
            </section>
            <section className="glass notes">
              <div className="row heading">
                <ListVideo size={23} />
                <h2>Findings</h2>
                {hasMore ? (
                  <div className="scope" role="group" aria-label="Filter findings">
                    <button aria-pressed={!showAll} onClick={() => setShowAll(false)}>
                      Priority {priority.length}
                    </button>
                    <button aria-pressed={showAll} onClick={() => setShowAll(true)}>
                      All {result.issues.length}
                    </button>
                  </div>
                ) : result ? (
                  <strong>{result.issues.length}</strong>
                ) : null}
              </div>
              {error && <p role="alert">{error}</p>}
              <div className="list" key={String(showAll)} aria-live="polite">
                {result?.warnings?.map((warning) => (
                  <p className="warning" key={warning}>
                    {warning}
                  </p>
                ))}
                {result?.issues.length ? (
                  result.issues.map((issue, i) =>
                    hasMore && !showAll && !priority.includes(i) ? null : (
                      <Fragment key={i}>
                        <button
                          className="finding"
                          aria-pressed={active === i}
                          onClick={() =>
                            seek(
                              issue.timestamp,
                              i,
                              issue.category === "audio" ? audioPrerollSeconds : 0,
                            )
                          }
                        >
                          <span className="row">
                            <time>{timecode(issue.timestamp)}</time>
                            {categories[issue.category] || issue.category}
                            <em className={issue.severity}>{issue.severity}</em>
                          </span>
                          {issue.category === "audio" ? (
                            <span className="unchecked">Audio clip · Press play to listen</span>
                          ) : result.evidence_seconds?.[i]?.length === 0 && (
                            <span className="unchecked">
                              {result.disputed_indices?.includes(i)
                                ? "Needs review · AI checks disagree"
                                : "Unchecked"}
                            </span>
                          )}
                          {issue.description}
                        </button>
                        {active === i &&
                          result.evidence_seconds?.[i]?.length > 1 && (
                            <div
                              className="evidence"
                              role="group"
                              aria-label="Compare frames"
                            >
                              <span>Compare frames</span>
                              {result.evidence_seconds[i].map((t) => (
                                <button
                                  key={t}
                                  aria-pressed={selectedTime === t}
                                  onClick={() => seek(t, i)}
                                >
                                  {timecode(t, 3)}
                                </button>
                              ))}
                            </div>
                          )}
                      </Fragment>
                    ),
                  )
                ) : (
                  <div className="empty">
                    {busy ? (
                      <LoaderCircle className="spin" />
                    ) : result ? (
                      <CircleCheck />
                    ) : (
                      <ScanLine />
                    )}
                    <h3>
                      {busy
                        ? "Reviewing episode · " + seconds + "s"
                        : result
                          ? "No issues flagged"
                          : "Preview your cut"}
                    </h3>
                    <p>
                      {busy
                        ? "You can keep watching while the review runs."
                        : result
                          ? "No findings in the material reviewed."
                          : hostedReview && !accessCode.trim()
                            ? "Enter the reviewer code below to start."
                            : "Start a review to see timecoded notes here."}
                    </p>
                  </div>
                )}
              </div>
              <div className="actions">
                {hostedReview && (
                  <div className="review-access">
                    <label htmlFor="review-access-code">Reviewer access code</label>
                    <input
                      id="review-access-code"
                      type="password"
                      placeholder="Paste your access code"
                      aria-describedby="review-access-hint"
                      autoComplete="off"
                      spellCheck={false}
                      value={accessCode}
                      onChange={(event) => setAccessCode(event.target.value)}
                      disabled={busy}
                      required
                    />
                    <p id="review-access-hint">
                      Use the code from your submission email to unlock Start review.
                    </p>
                  </div>
                )}
                {result && (
                  <div className="metrics">
                    <Clock3 size={15} />
                    {result.elapsed_seconds.toFixed(1)}s · $
                    {result.cost_usd.toFixed(5)} estimated · {result.model}
                  </div>
                )}
                <button
                  className="primary"
                  onClick={review}
                  disabled={!ready || busy || (hostedReview && !accessCode.trim())}
                >
                  {result ? <RefreshCw size={18} /> : <Sparkles size={18} />}
                  {busy
                    ? "Review in progress"
                    : result
                      ? "Review again"
                      : "Start review"}
                </button>
                <small>
                  {result
                    ? result.transcript_segments > 0
                      ? `Dialogue included · ${result.transcript_segments} transcribed clips`
                      : "Visual review only"
                    : "Paid OpenAI review · Sampled frames and audio when enabled"}
                </small>
              </div>
            </section>
          </div>
        </main>
      )}
      <dialog className="glass" ref={help}>
        <button
          className="round"
          aria-label="Close"
          onClick={() => help.current?.close()}
        >
          <X size={20} />
        </button>
        <h2>How it works</h2>
        <p>
          Choose a video to preview it locally. Start review uploads a temporary
          copy to the backend. The paid review sends sampled frames and, when
          enabled, audio clips to OpenAI. It checks the dialogue against the
          action and follows the story across cuts.
        </p>
        <p>
          Select a finding to pause at the sampled frame or near a
          flagged phrase. Press play to hear the line. When more frames
          support the note, select their timecodes to compare. Priority shows
          the strongest visual findings. All includes audio and other suggestions,
          flags disagreements between AI checks and marks unchecked notes.
          The optional vocal delivery check covers selected clips.
          Dialogue timing is approximate.
        </p>
      </dialog>
    </>
  );
}
