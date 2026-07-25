"use strict";

const CLASSIFICATIONS = [
  "stream_chat",
  "subtitle",
  "game_ui",
  "in_game_chat",
  "document_or_web",
  "mixed",
  "none",
  "uncertain",
];
const INSERTION_EDGES = ["top", "bottom", "left", "right", "none", "unknown"];
const SCROLL_DIRECTIONS = ["up", "down", "left", "right", "none", "mixed", "unknown"];
const STRESSORS = [
  "transparent",
  "moving_background",
  "animated_emote",
  "occluded",
  "multiple_text_regions",
  "dense_chat",
  "small_font",
];
const TEMPORAL_BOOLEAN_FIELDS = [
  "existing_rows_move",
  "geometry_persistent",
  "in_place_text_replacement",
  "animation_only",
  "layout_change",
];

const elements = {
  reviewer: document.querySelector("#reviewer"),
  loadReviewer: document.querySelector("#load-reviewer"),
  position: document.querySelector("#position"),
  trackId: document.querySelector("#track-id"),
  savedState: document.querySelector("#saved-state"),
  clip: document.querySelector("#clip"),
  clipMessage: document.querySelector("#clip-message"),
  candidateOverlay: document.querySelector("#candidate-overlay"),
  chatOverlay: document.querySelector("#chat-overlay"),
  previousFrame: document.querySelector("#previous-frame"),
  nextFrame: document.querySelector("#next-frame"),
  replay: document.querySelector("#replay"),
  videoTime: document.querySelector("#video-time"),
  videoId: document.querySelector("#video-id"),
  timeRange: document.querySelector("#time-range"),
  candidateSource: document.querySelector("#candidate-source"),
  split: document.querySelector("#split"),
  previousTrack: document.querySelector("#previous-track"),
  nextTrack: document.querySelector("#next-track"),
  nextUnreviewed: document.querySelector("#next-unreviewed"),
  form: document.querySelector("#label-form"),
  classification: document.querySelector("#classification"),
  bboxList: document.querySelector("#bbox-list"),
  addBbox: document.querySelector("#add-bbox"),
  copyCandidate: document.querySelector("#copy-candidate"),
  insertionEdge: document.querySelector("#insertion-edge"),
  scrollDirection: document.querySelector("#scroll-direction"),
  existingRowsMove: document.querySelector("#existing-rows-move"),
  geometryPersistent: document.querySelector("#geometry-persistent"),
  inPlaceTextReplacement: document.querySelector("#in-place-text-replacement"),
  animationOnly: document.querySelector("#animation-only"),
  layoutChange: document.querySelector("#layout-change"),
  layoutChangeSeconds: document.querySelector("#layout-change-seconds"),
  useCurrentTime: document.querySelector("#use-current-time"),
  stressors: document.querySelector("#stressors"),
  referenceEnabled: document.querySelector("#reference-enabled"),
  referenceFields: document.querySelector("#reference-fields"),
  referenceSource: document.querySelector("#reference-source"),
  displayOffset: document.querySelector("#display-offset"),
  referenceMessages: document.querySelector("#reference-messages"),
  offsetEvidence: document.querySelector("#offset-evidence"),
  notes: document.querySelector("#notes"),
  formMessage: document.querySelector("#form-message"),
  save: document.querySelector("#save"),
};

const temporalElements = {
  existing_rows_move: elements.existingRowsMove,
  geometry_persistent: elements.geometryPersistent,
  in_place_text_replacement: elements.inPlaceTextReplacement,
  animation_only: elements.animationOnly,
  layout_change: elements.layoutChange,
};

const state = {
  reviewer: "",
  tracks: [],
  defaultLabel: null,
  index: -1,
  dirty: false,
  loading: false,
};

function addOptions(select, values) {
  select.replaceChildren();
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    select.append(option);
  }
}

function setupControls() {
  addOptions(elements.classification, CLASSIFICATIONS);
  addOptions(elements.insertionEdge, INSERTION_EDGES);
  addOptions(elements.scrollDirection, SCROLL_DIRECTIONS);
  for (const select of document.querySelectorAll(".tri-state")) {
    for (const [value, label] of [["", "unknown"], ["true", "yes"], ["false", "no"]]) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label;
      select.append(option);
    }
  }
  for (const stressor of STRESSORS) {
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = stressor;
    label.append(checkbox, document.createTextNode(stressor));
    elements.stressors.append(label);
  }
}

function setDirty(dirty) {
  state.dirty = dirty;
  elements.savedState.textContent = dirty ? "저장 안 됨" : "저장됨";
  elements.savedState.className = `status-pill ${dirty ? "dirty" : "saved"}`;
}

function canNavigate() {
  return !state.dirty || window.confirm("저장하지 않은 변경을 버릴까요?");
}

function currentTrack() {
  return state.index >= 0 ? state.tracks[state.index] : null;
}

function cloneEditableLabel(label) {
  const source = label || state.defaultLabel;
  return JSON.parse(JSON.stringify({
    classification: source.classification,
    chat_bboxes_norm: source.chat_bboxes_norm,
    temporal: source.temporal,
    stressors: source.stressors,
    reference: source.reference,
    notes: source.notes,
  }));
}

function triStateValue(value) {
  if (value === true) return "true";
  if (value === false) return "false";
  return "";
}

function parseTriState(value) {
  if (value === "true") return true;
  if (value === "false") return false;
  return null;
}

function addBboxRow(bbox = [0, 0, 0.25, 0.25]) {
  const row = document.createElement("div");
  row.className = "bbox-row";
  const names = ["x", "y", "w", "h"];
  for (let index = 0; index < 4; index += 1) {
    const input = document.createElement("input");
    input.type = "number";
    input.min = index < 2 ? "0" : "0.001";
    input.max = "1";
    input.step = "0.001";
    input.value = Number(bbox[index]).toFixed(3);
    input.setAttribute("aria-label", names[index]);
    row.append(input);
  }
  const remove = document.createElement("button");
  remove.type = "button";
  remove.textContent = "삭제";
  remove.addEventListener("click", () => {
    row.remove();
    renderChatOverlays();
    setDirty(true);
  });
  row.append(remove);
  elements.bboxList.append(row);
  renderChatOverlays();
}

function readBboxes() {
  return [...elements.bboxList.querySelectorAll(".bbox-row")].map((row) =>
    [...row.querySelectorAll("input")].map((input) => Number(input.value))
  );
}

function drawOverlay(container, bbox, label, candidate = false) {
  const box = document.createElement("div");
  box.className = `bbox-overlay${candidate ? " candidate" : ""}`;
  box.style.left = `${bbox[0] * 100}%`;
  box.style.top = `${bbox[1] * 100}%`;
  box.style.width = `${bbox[2] * 100}%`;
  box.style.height = `${bbox[3] * 100}%`;
  const caption = document.createElement("span");
  caption.textContent = label;
  box.append(caption);
  container.append(box);
}

function renderChatOverlays() {
  elements.chatOverlay.replaceChildren();
  for (const [index, bbox] of readBboxes().entries()) {
    if (bbox.every(Number.isFinite)) {
      drawOverlay(elements.chatOverlay, bbox, `chat ${index + 1}`);
    }
  }
}

function populateForm(label) {
  const editable = cloneEditableLabel(label);
  elements.classification.value = editable.classification;
  elements.bboxList.replaceChildren();
  for (const bbox of editable.chat_bboxes_norm) addBboxRow(bbox);
  elements.insertionEdge.value = editable.temporal.insertion_edge;
  elements.scrollDirection.value = editable.temporal.scroll_direction;
  for (const field of TEMPORAL_BOOLEAN_FIELDS) {
    temporalElements[field].value = triStateValue(editable.temporal[field]);
  }
  elements.layoutChangeSeconds.value =
    editable.temporal.layout_change_seconds ?? "";
  for (const checkbox of elements.stressors.querySelectorAll("input")) {
    checkbox.checked = editable.stressors.includes(checkbox.value);
  }
  const reference = editable.reference;
  elements.referenceEnabled.checked = reference !== null;
  elements.referenceFields.hidden = reference === null;
  elements.referenceSource.value = reference?.source ?? "";
  elements.displayOffset.value = reference?.display_offset_seconds ?? "";
  elements.referenceMessages.value = reference?.messages.join("\n") ?? "";
  elements.offsetEvidence.value = reference?.offset_evidence ?? "";
  elements.notes.value = editable.notes;
  setDirty(false);
}

function renderTrack() {
  const track = currentTrack();
  if (!track) return;
  elements.position.textContent = `${state.index + 1} / ${state.tracks.length}`;
  elements.trackId.textContent = track.track_id;
  elements.videoId.textContent = `${track.video_id} · ${track.video_path}`;
  elements.timeRange.textContent =
    `${track.start_seconds.toFixed(3)}–${track.end_seconds.toFixed(3)} s`;
  elements.candidateSource.textContent = track.candidate_source;
  elements.split.textContent = track.split || "split 미생성";
  elements.candidateOverlay.replaceChildren();
  drawOverlay(
    elements.candidateOverlay,
    track.candidate_bbox_norm,
    "candidate",
    true,
  );
  elements.clipMessage.hidden = track.clip_ready;
  elements.clipMessage.textContent = track.clip_ready
    ? ""
    : "clip이 없습니다. prepare-clips를 먼저 실행하세요.";
  elements.clip.hidden = !track.clip_ready;
  elements.clip.removeAttribute("src");
  if (track.clip_ready) {
    elements.clip.src = `${track.clip_url}?revision=${encodeURIComponent(track.label?.revision_id || "none")}`;
    elements.clip.load();
  }
  populateForm(track.label);
  elements.previousTrack.disabled = state.index === 0;
  elements.nextTrack.disabled = state.index === state.tracks.length - 1;
  elements.formMessage.textContent = track.label
    ? `현재 revision: ${track.label.revision_id}`
    : "이 reviewer의 첫 검수입니다.";
  elements.formMessage.className = "";
}

async function loadTracks() {
  if (!canNavigate()) return;
  const reviewer = elements.reviewer.value.trim();
  if (!reviewer) {
    elements.trackId.textContent = "Reviewer ID가 필요합니다";
    return;
  }
  state.loading = true;
  elements.loadReviewer.disabled = true;
  try {
    const response = await fetch(`/api/tracks?reviewer=${encodeURIComponent(reviewer)}`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "track을 불러오지 못했습니다");
    state.reviewer = reviewer;
    state.tracks = data.tracks;
    state.defaultLabel = data.default_label;
    state.index = state.tracks.length ? 0 : -1;
    localStorage.setItem("adaptive-ocr-reviewer", reviewer);
    if (!state.tracks.length) {
      elements.trackId.textContent = "candidate manifest가 비어 있습니다";
      elements.position.textContent = "0 / 0";
      return;
    }
    renderTrack();
  } catch (error) {
    elements.trackId.textContent = error.message;
  } finally {
    state.loading = false;
    elements.loadReviewer.disabled = false;
  }
}

function moveTo(index) {
  if (!canNavigate()) return;
  if (index < 0 || index >= state.tracks.length) return;
  state.index = index;
  renderTrack();
}

function moveToNextUnreviewed() {
  if (!canNavigate()) return;
  const start = Math.max(state.index + 1, 0);
  const ordered = [
    ...state.tracks.slice(start),
    ...state.tracks.slice(0, start),
  ];
  const target = ordered.find((track) => track.label === null);
  if (!target) {
    elements.formMessage.textContent = "이 reviewer의 미검수 track이 없습니다.";
    return;
  }
  state.index = state.tracks.indexOf(target);
  renderTrack();
}

function buildPayload() {
  const reference = elements.referenceEnabled.checked
    ? {
        messages: elements.referenceMessages.value
          .split("\n")
          .map((line) => line.trim())
          .filter(Boolean),
        source: elements.referenceSource.value.trim(),
        display_offset_seconds:
          elements.displayOffset.value === ""
            ? null
            : Number(elements.displayOffset.value),
        offset_evidence: elements.offsetEvidence.value,
      }
    : null;
  const temporal = {
    insertion_edge: elements.insertionEdge.value,
    scroll_direction: elements.scrollDirection.value,
    layout_change_seconds:
      elements.layoutChangeSeconds.value === ""
        ? null
        : Number(elements.layoutChangeSeconds.value),
  };
  for (const field of TEMPORAL_BOOLEAN_FIELDS) {
    temporal[field] = parseTriState(temporalElements[field].value);
  }
  return {
    reviewer: state.reviewer,
    classification: elements.classification.value,
    chat_bboxes_norm: readBboxes(),
    temporal,
    stressors: [...elements.stressors.querySelectorAll("input:checked")].map(
      (checkbox) => checkbox.value,
    ),
    reference,
    notes: elements.notes.value,
  };
}

async function saveLabel(event) {
  event.preventDefault();
  const track = currentTrack();
  if (!track || !state.reviewer) return;
  elements.save.disabled = true;
  elements.formMessage.className = "";
  elements.formMessage.textContent = "저장 중…";
  try {
    const response = await fetch(
      `/api/labels/${encodeURIComponent(track.track_id)}`,
      {
        method: "PUT",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(buildPayload()),
      },
    );
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "저장하지 못했습니다");
    track.label = data;
    setDirty(false);
    elements.formMessage.textContent = `저장됨: ${data.revision_id}`;
  } catch (error) {
    elements.formMessage.textContent = error.message;
    elements.formMessage.className = "error";
  } finally {
    elements.save.disabled = false;
  }
}

setupControls();
elements.reviewer.value = localStorage.getItem("adaptive-ocr-reviewer") || "";
elements.loadReviewer.addEventListener("click", loadTracks);
elements.reviewer.addEventListener("keydown", (event) => {
  if (event.key === "Enter") loadTracks();
});
elements.previousTrack.addEventListener("click", () => moveTo(state.index - 1));
elements.nextTrack.addEventListener("click", () => moveTo(state.index + 1));
elements.nextUnreviewed.addEventListener("click", moveToNextUnreviewed);
elements.previousFrame.addEventListener("click", () => {
  elements.clip.currentTime = Math.max(0, elements.clip.currentTime - 1 / 30);
});
elements.nextFrame.addEventListener("click", () => {
  elements.clip.currentTime = Math.min(
    elements.clip.duration || Infinity,
    elements.clip.currentTime + 1 / 30,
  );
});
elements.replay.addEventListener("click", () => {
  elements.clip.currentTime = 0;
  elements.clip.play();
});
elements.clip.addEventListener("timeupdate", () => {
  elements.videoTime.value = `${elements.clip.currentTime.toFixed(3)} s`;
});
elements.addBbox.addEventListener("click", () => {
  addBboxRow();
  setDirty(true);
});
elements.copyCandidate.addEventListener("click", () => {
  const track = currentTrack();
  if (!track) return;
  elements.bboxList.replaceChildren();
  addBboxRow(track.candidate_bbox_norm);
  setDirty(true);
});
elements.bboxList.addEventListener("input", () => {
  renderChatOverlays();
  setDirty(true);
});
elements.referenceEnabled.addEventListener("change", () => {
  elements.referenceFields.hidden = !elements.referenceEnabled.checked;
  setDirty(true);
});
elements.layoutChange.addEventListener("change", () => {
  if (elements.layoutChange.value !== "true") {
    elements.layoutChangeSeconds.value = "";
  }
});
elements.useCurrentTime.addEventListener("click", () => {
  const track = currentTrack();
  if (!track) return;
  elements.layoutChange.value = "true";
  elements.layoutChangeSeconds.value = (
    track.start_seconds + elements.clip.currentTime
  ).toFixed(3);
  setDirty(true);
});
elements.form.addEventListener("input", () => setDirty(true));
elements.form.addEventListener("change", () => setDirty(true));
elements.form.addEventListener("submit", saveLabel);
window.addEventListener("beforeunload", (event) => {
  if (state.dirty) event.preventDefault();
});

if (elements.reviewer.value) loadTracks();
