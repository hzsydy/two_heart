"use strict";

const byId = (id) => document.getElementById(id);
const roomPattern = /^[23456789ABCDEFGHJKLMNPQRSTUVWXYZ]{6}$/;
const apiBase = new URL("./api/rooms", location.href);
const infoUrl = new URL("./api/info", location.href);
const ranks = { 11: "J", 12: "Q", 13: "K", 14: "A" };
const suitOrder = ["s", "h", "c", "d"];
const suits = { s: "♠", h: "♥", c: "♣", d: "♦" };
const suitKeys = { s: "spades", h: "hearts", c: "clubs", d: "diamonds" };
const seatPositions = {
  3: ["south", "north-west", "north-east"],
  4: ["south", "west", "north", "east"],
  5: ["south", "west", "north-west", "north-east", "east"],
  6: ["south", "south-west", "north-west", "north", "north-east", "south-east"],
  7: ["south", "south-west", "west", "north-west", "north-east", "east", "south-east"],
};

let session;
let state;
let pollTimer;
let pollController;
let busy = false;
let entryBusy = false;
let settingsKey = "";
let handKey = "";
let trackerKey = "";
let spectatorHandsKey = "";
let selected = new Set();
let manualTurn;
let historyVersion = null;
let historyFlight;
let historyEntries;
let invitedRoom = "";
let connected = true;
let inviteCopied = false;
let aiInfo = null;
let botElos = { easy: 1200, medium: 1265, hard: 1337 };
let activeRooms = [];
let roomsLoadError = false;
const shownErrors = new Map();

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function showError(id, issue = null) {
  const node = byId(id);
  if (typeof issue === "string") issue = { code: issue };
  if (issue) shownErrors.set(id, issue);
  else shownErrors.delete(id);
  node.textContent = issue ? t(issue.code, issue.values, issue.message || t("serviceUnavailable")) : "";
  node.hidden = !issue;
}

function roomLink(code, spectate = false) {
  const url = new URL(location.pathname, location.origin);
  if (code) {
    url.searchParams.set("room", code);
    if (spectate) url.searchParams.set("spectate", "1");
  }
  return url;
}

function storedSession(code) {
  return sessionStorage.getItem(`two-heart:${code}`);
}

function forgetSession(code) {
  sessionStorage.removeItem(`two-heart:${code}`);
  if (sessionStorage.getItem("two-heart:last-room") === code) {
    sessionStorage.removeItem("two-heart:last-room");
  }
}

function phaseLabel(room) {
  const map = {
    lobby: "phaseLobby",
    pass: "phasePass",
    play: "phasePlay",
    round_end: "phaseRoundEnd",
    match_end: "phaseMatchEnd",
  };
  return t(map[room.phase] || "phaseLobby", { round: room.round || 1 });
}

function renderRoomList() {
  const section = byId("room-list-section");
  const container = byId("room-list");
  if (!section || !container) return;
  section.hidden = Boolean(invitedRoom);
  if (section.hidden) return;
  if (roomsLoadError) {
    container.replaceChildren(element("p", "room-list-empty", t("roomListError")));
    return;
  }
  if (!activeRooms.length) {
    container.replaceChildren(element("p", "room-list-empty", t("noActiveRooms")));
    return;
  }
  const items = activeRooms.map((room) => {
    const item = element("div", "room-list-item");
    const meta = element("div", "room-list-meta");
    const top = element("div", "room-list-top");
    top.append(
      element("span", "room-list-code", room.code),
      element("span", "room-list-phase", phaseLabel(room)),
    );
    const names = (room.players || []).map(playerName).join(", ");
    const occupancy = t("roomOccupancy", { count: room.playerCount, capacity: room.capacity });
    const playersLine = element("span", "room-list-players", names ? `${occupancy} · ${names}` : occupancy);
    playersLine.title = playersLine.textContent;
    meta.append(top, playersLine);
    const btn = element("button", "button secondary compact", t("spectate"));
    btn.type = "button";
    btn.dataset.spectateCode = room.code;
    btn.disabled = entryBusy;
    item.append(meta, btn);
    return item;
  });
  container.replaceChildren(...items);
}

async function loadActiveRooms() {
  const refreshBtn = byId("refresh-rooms");
  if (refreshBtn) refreshBtn.disabled = true;
  try {
    const data = await request("");
    activeRooms = Array.isArray(data?.rooms) ? data.rooms : [];
    roomsLoadError = false;
  } catch {
    roomsLoadError = true;
  } finally {
    if (refreshBtn) refreshBtn.disabled = false;
    renderRoomList();
  }
}

function renderEntry() {
  const code = invitedRoom;
  byId("entry-heading").textContent = t(code ? "joinTitle" : "entry");
  byId("entry-description").textContent = code ? t("invited", { code }) : t("entryDescription");
  byId("create-room").hidden = Boolean(code);
  byId("create-options").hidden = Boolean(code);
  byId("entry-divider").hidden = Boolean(code);
  byId("clear-invite").hidden = !code;
  const lastRoom = sessionStorage.getItem("two-heart:last-room");
  byId("resume-room").hidden = !lastRoom || !storedSession(lastRoom) || lastRoom === code;
  byId("resume-room").textContent = t("resume", { code: lastRoom || "" });
  renderRoomList();
  const versionNode = byId("ai-version");
  if (!aiInfo) {
    versionNode.hidden = true;
  } else if (aiInfo.mode === "rl") {
    const games = aiInfo.games ? Number(aiInfo.games).toLocaleString(locale === "zh" ? "zh-CN" : "en-US") : "—";
    const elo = aiInfo.elo ? `Elo ${Math.round(Number(aiInfo.elo))} · ` : "";
    versionNode.textContent = t("aiVersionRL", {
      version: aiInfo.version || "RL",
      elo,
      iter: aiInfo.iter ?? "—",
      games,
    });
    versionNode.hidden = false;
  } else {
    versionNode.textContent = t("aiVersionHeuristic", { version: aiInfo.version || "Heuristic" });
    versionNode.hidden = false;
  }
}

function renderBotElos() {
  for (const node of document.querySelectorAll("[data-bot-elo]")) {
    const elo = botElos[node.dataset.botElo];
    if (elo !== undefined) node.textContent = `Elo ${Math.round(Number(elo))}`;
  }
}

async function loadServerInfo() {
  try {
    const response = await fetch(infoUrl, { cache: "no-store" });
    if (!response.ok) return;
    const data = await response.json();
    if (data?.ai) {
      aiInfo = data.ai;
      if (data.ai.botElos && typeof data.ai.botElos === "object") {
        botElos = { ...botElos, ...data.ai.botElos };
        renderBotElos();
      }
      renderEntry();
      if (state) renderRoom();
    }
  } catch {
    // Non-fatal: keep version note hidden if info endpoint is unreachable.
  }
}

function stopPolling() {
  clearTimeout(pollTimer);
  pollTimer = undefined;
  if (pollController) {
    pollController.abort();
    pollController = undefined;
  }
}

function showHome(code = "", issue = null) {
  stopPolling();
  session = undefined;
  state = undefined;
  busy = false;
  byId("room").hidden = true;
  byId("home").hidden = false;
  byId("room-code").value = code;
  invitedRoom = code;
  byId("nickname").value = sessionStorage.getItem("two-heart:nickname") || "";
  renderEntry();
  showError("entry-error", issue);
  history.replaceState(null, "", roomLink(code));
  if (!code) loadActiveRooms();
}

async function request(suffix = "", options = {}) {
  const headers = new Headers();
  if (options.token) headers.set("Authorization", `Bearer ${options.token}`);
  if (options.data !== undefined) headers.set("Content-Type", "application/json");
  let response;
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs ?? 8000;
  let timedOut = false;
  const timeout = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const externalSignal = options.signal;
  const onExternalAbort = () => controller.abort();
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort();
    else externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }
  try {
    response = await fetch(`${apiBase}${suffix}`, {
      method: options.data === undefined ? "GET" : "POST",
      headers,
      body: options.data === undefined ? undefined : JSON.stringify(options.data),
      cache: "no-store",
      signal: controller.signal,
    });
  } catch (error) {
    if (!timedOut && externalSignal?.aborted) {
      throw Object.assign(new Error("aborted"), { aborted: true });
    }
    throw Object.assign(new Error(t("connectionLost")), { code: "connectionLost" });
  } finally {
    clearTimeout(timeout);
    if (externalSignal) externalSignal.removeEventListener("abort", onExternalAbort);
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw Object.assign(new Error(data.error || t("serviceUnavailable")), {
      status: response.status,
      code: data.code || "serviceUnavailable",
      values: data.values ?? {},
    });
  }
  return data;
}

function connectionStatus(online) {
  connected = online;
  const indicator = byId("connection");
  const text = t(online ? "online" : "reconnecting");
  if (indicator.textContent !== text) indicator.textContent = text;
  indicator.classList.toggle("offline", !online);
}

function acceptState(next) {
  if (!next || next.code !== session?.code || (state && next.revision <= state.revision)) return;
  const isSpectator = Boolean(next.spectator || next.you === null);
  const sameTurn = next.turnRevision === state?.turnRevision;
  const hand = new Set(next.hand.map((card) => card.id));
  selected = !isSpectator && next.phase === state?.phase && !next.players[next.you]?.autoplay
    && (next.phase !== "play" || sameTurn)
    ? new Set([...selected].filter((id) => hand.has(id)))
    : new Set();
  if (!isSpectator && next.phase === "pass" && next.passed) selected = new Set(next.passed);
  state = next;
  if (isSpectator || state.phase !== "play" || !canSelect()) {
    manualTurn = undefined;
  } else if (!manualTurn || !sameTurn) {
    const lead = state.plays[0]?.cards ?? [];
    const suited = state.hand.filter((card) => card.suit === lead[0]?.suit);
    const discards = Math.max(0, lead.length - suited.length);
    const locked = new Set(discards ? suited.map((card) => card.id) : []);
    manualTurn = { discards, locked, index: 0, options: null, loading: false };
    for (const id of locked) selected.add(id);
  }
  renderRoom();
}

async function poll(current) {
  if (current !== session) return;
  pollTimer = undefined;
  const useLongPoll = Boolean(state) && !document.hidden;
  const waitSeconds = useLongPoll ? 15 : 0;
  let delay = document.hidden ? 2500 : (useLongPoll ? 50 : 200);
  const controller = new AbortController();
  pollController = controller;
  try {
    const query = state
      ? `?after=${state.revision}${waitSeconds ? `&wait=${waitSeconds}` : ""}`
      : "";
    const path = current.spectator ? `/${current.code}/spectate${query}` : `/${current.code}${query}`;
    const opts = {
      signal: controller.signal,
      timeoutMs: waitSeconds ? (waitSeconds + 8) * 1000 : 8000,
    };
    if (!current.spectator) opts.token = current.token;
    const next = await request(path, opts);
    if (session !== current) return;
    connectionStatus(true);
    acceptState(next);
  } catch (error) {
    if (error?.aborted || session !== current) return;
    if (error.status === 401 || error.status === 404) {
      if (!current.spectator) forgetSession(current.code);
      showHome("", error);
      return;
    }
    delay = 2000;
    connectionStatus(false);
    if (!state) showError("entry-error", "reconnectingRoom");
  } finally {
    if (pollController === controller) pollController = undefined;
  }
  if (session === current) {
    pollTimer = setTimeout(() => poll(current), delay);
  }
}

document.addEventListener("visibilitychange", () => {
  if (!document.hidden && session && pollTimer !== undefined) {
    clearTimeout(pollTimer);
    pollTimer = undefined;
    poll(session);
  }
});

function resetRoomSession() {
  state = undefined;
  settingsKey = "";
  handKey = "";
  trackerKey = "";
  spectatorHandsKey = "";
  selected = new Set();
  manualTurn = undefined;
  historyVersion = null;
  historyFlight = undefined;
  historyEntries = undefined;
  byId("history-content").replaceChildren();
  byId("tracker-suits").replaceChildren();
  byId("spectator-hands").replaceChildren();
  inviteCopied = false;
  connectionStatus(true);
  byId("invite-fallback").hidden = true;
  showError("room-error");
}

function openRoom(code, token, initial) {
  stopPolling();
  session = { code, token, spectator: false };
  sessionStorage.setItem(`two-heart:${code}`, token);
  sessionStorage.setItem("two-heart:last-room", code);
  history.replaceState(null, "", roomLink(code));
  resetRoomSession();
  acceptState(initial);
  if (initial) pollTimer = setTimeout(() => poll(session), 50);
  else poll(session);
}

function openSpectate(code, initial) {
  stopPolling();
  session = { code, token: null, spectator: true };
  history.replaceState(null, "", roomLink(code, true));
  resetRoomSession();
  acceptState(initial);
  if (initial) pollTimer = setTimeout(() => poll(session), 50);
  else poll(session);
}

function rankText(card) {
  return String(ranks[card.rank] ?? card.rank);
}

function redCard(card) {
  return card.suit === "d" || (card.suit === "h" && card.rank !== 15);
}

function passDirection(offset, capacity) {
  const right = capacity - offset;
  if (offset === right) return t("acrossPass");
  return offset < right ? t("leftPass", { count: offset }) : t("rightPass", { count: right });
}

function passDescription(offset, capacity) {
  return t("passDescription", { direction: passDirection(offset, capacity) });
}

const botTierKeys = { easy: "botTierEasy", medium: "botTierMedium", hard: "botTierHard" };

function playerName(player) {
  if (!player.computer) return player.name;
  const tierKey = botTierKeys[player.botLevel];
  if (!tierKey) return t("botName", { number: player.computerNumber });
  const elo = botElos[player.botLevel];
  return t("botNameLeveled", {
    number: player.computerNumber,
    tier: t(tierKey),
    elo: elo !== undefined ? Math.round(Number(elo)) : "",
  });
}

function cardLabel(card) {
  if (card.rank > 14) return t(card.rank === 15 ? "smallJoker" : "bigJoker");
  return t("namedCard", { suit: t(suitKeys[card.suit]), rank: rankText(card) });
}

function cardFace(card) {
  const face = element("span", "card-face");
  face.classList.toggle("joker-face", card.rank > 14);
  if (card.rank > 14) {
    const hat = element("span", "jester-hat");
    hat.setAttribute("aria-hidden", "true");
    face.append(hat);
    face.setAttribute("role", "img");
    face.setAttribute("aria-label", cardLabel(card));
    face.title = cardLabel(card);
  } else {
    face.textContent = `${suits[card.suit]}${rankText(card)}`;
  }
  return face;
}

function inlineCard(card) {
  const face = cardFace(card);
  if (card.rank > 14) {
    face.classList.add("joker-chip");
    face.classList.toggle("red", redCard(card));
  } else {
    face.classList.toggle("inline-card-red", redCard(card));
  }
  return face;
}

function inlineCards(cards) {
  const list = element("span", "inline-cards");
  list.append(...cards.map(inlineCard));
  return list;
}

function localizedParts(key, values) {
  return t(key).split(/\{(\w+)\}/g).map((part, index) => index % 2 ? values[part] ?? "" : part);
}

function renderSeats(plays = [], winner = null) {
  const bySeat = new Map(plays.map((play) => [play.seat, play.cards]));
  const anchor = state.you ?? 0;
  const seats = seatPositions[state.capacity].map((position, offset) => {
    const seat = (anchor + offset) % state.capacity;
    const player = state.players[seat];
    const spot = element("div", `table-spot ${position}`);
    const item = element("div", "seat");
    item.classList.toggle("active", seat === state.turn);
    item.classList.toggle("seat-empty", !player);
    const name = player ? playerName(player) : t("emptySeat");
    const title = element("strong", "", name);
    title.title = title.textContent;
    item.append(title);
    spot.append(item);
    if (!player) return spot;
    const roles = [seat === state.you ? t("you") : "", seat === 0 ? t("host") : ""].filter(Boolean);
    if (player.autoplay) roles.push(t("autoplayOn"));
    if (state.phase === "pass") roles.push(t(player.passed ? "passed" : "passing"));
    if (state.phase === "play") {
      const turn = t(player.computer || player.autoplay ? "thinking" : "playing");
      roles.push(seat === state.turn ? turn : t("cardCount", { count: player.count }));
    }
    item.append(element("span", "", roles.join(" · ") || t("seated")));
    if (state.phase === "play" && state.trackerMode === "voids" && state.voids) {
      const voidSuits = suitOrder.filter((suit) => state.voids[suit]?.includes(seat));
      if (voidSuits.length) {
        const badge = element("div", "seat-voids");
        badge.title = t("seatVoidTitle", { suits: voidSuits.map((suit) => t(suitKeys[suit])).join(" / ") });
        badge.append(element("span", "seat-void-label", t("seatVoidLabel")));
        for (const suit of voidSuits) {
          const sym = element("span", "seat-void-suit", suits[suit]);
          sym.classList.toggle("tracker-red", suit === "h" || suit === "d");
          badge.append(sym);
        }
        item.append(badge);
      }
    }
    const cards = bySeat.get(seat);
    if (cards) {
      const pile = element("div", "play-cards");
      pile.classList.toggle("winner", seat === winner);
      pile.setAttribute("role", "group");
      pile.setAttribute("aria-label", t("playedBy", { name }));
      for (const card of cards) {
        const face = cardFace(card);
        face.classList.add("small-card");
        face.classList.toggle("red", redCard(card));
        pile.append(face);
      }
      spot.append(pile);
    }
    return spot;
  });
  byId("seats").replaceChildren(...seats);
}

function buildRuleTags() {
  const penalty = state.throwPenalty || 0;
  const tracker = state.trackerMode || "cards";
  const listed = state.listed !== false;
  const spectateHands = state.spectateHands !== false;
  const trackerKeyMap = {
    off: "ruleTagTrackerOff",
    cards: "ruleTagTrackerCards",
    voids: "ruleTagTrackerVoids",
  };
  const penaltyTag = element(
    "span",
    `room-rule-tag${penalty ? " accent" : ""}`,
    t(penalty ? "ruleTagThrowThree" : "ruleTagThrowNone"),
  );
  const trackerTag = element(
    "span",
    `room-rule-tag${tracker === "voids" ? " accent" : ""}`,
    t(trackerKeyMap[tracker] || "ruleTagTrackerCards"),
  );
  const listedTag = element(
    "span",
    `room-rule-tag${listed ? "" : " accent"}`,
    t(listed ? "ruleTagListed" : "ruleTagPrivate"),
  );
  const obTag = element(
    "span",
    `room-rule-tag${spectateHands ? "" : " accent"}`,
    t(spectateHands ? "ruleTagObHandsOn" : "ruleTagObHandsOff"),
  );
  return [penaltyTag, trackerTag, listedTag, obTag];
}

function renderScore() {
  const settled = ["round_end", "match_end"].includes(state.phase);
  const finished = state.phase === "match_end";
  const low = Math.min(...state.players.map((player) => player.total));
  byId("round-column").textContent = t(settled ? "dealAdded" : "dealScore");
  byId("limit-label").textContent = t("endsAt", { limit: state.limit });
  const scoreRules = byId("score-rules");
  if (scoreRules) {
    scoreRules.hidden = state.phase === "lobby";
    if (!scoreRules.hidden) scoreRules.replaceChildren(...buildRuleTags());
  }
  const rows = state.players.map((player, seat) => {
    const row = element("tr", seat === state.you ? "mine" : "");
    const name = element("td", "", playerName(player));
    if (seat === state.you) name.append(element("small", "", t("you")));
    const lost = finished && player.total >= state.limit;
    const total = element("td", lost ? "lost" : finished && player.total === low ? "winner" : "", player.total);
    if (lost) total.append(element("small", "", t("lost")));
    row.append(name, element("td", "", settled ? player.added : player.score), total);
    return row;
  });
  byId("scores").replaceChildren(...rows);
}

function renderTracker() {
  const panel = byId("card-tracker");
  const mode = state.trackerMode || "cards";
  const visible = ["pass", "play"].includes(state.phase) && mode !== "off" && Boolean(state.remaining);
  panel.hidden = !visible;
  if (!visible) return;
  const note = panel.querySelector(".tracker-note");
  if (note) note.textContent = t(mode === "voids" ? "trackerVoidNote" : "trackerNote");
  const ledSuit = state.phase === "play" ? state.plays[0]?.cards[0]?.suit || "" : "";
  const voids = mode === "voids" && state.voids ? state.voids : null;
  const voidKey = voids ? suitOrder.map((suit) => (voids[suit] || []).join(",")).join("|") : "";
  const key = `${locale}:${mode}:${ledSuit}:${suitOrder.map((suit) => (state.remaining[suit] || []).join(",")).join("|")}:${voidKey}`;
  if (key === trackerKey) return;
  const container = byId("tracker-suits");
  let total = 0;
  for (const suit of suitOrder) {
    const remainingRanks = state.remaining[suit] || [];
    const count = remainingRanks.length;
    total += count;
    let item = container.querySelector(`details[data-suit="${suit}"]`);
    if (!item) {
      item = element("details", "tracker-suit");
      item.dataset.suit = suit;
      const head = element("summary", "tracker-suit-head");
      const name = element("span", "tracker-suit-name");
      name.classList.toggle("tracker-red", suit === "h" || suit === "d");
      const voidLine = element("span", "tracker-suit-voids");
      voidLine.hidden = true;
      head.append(name, element("span", "tracker-suit-count"), voidLine);
      item.append(head, element("div", "tracker-cards"));
      container.append(item);
    }
    item.classList.toggle("empty", !count);
    item.classList.toggle("led", suit === ledSuit);
    const name = item.querySelector(".tracker-suit-name");
    name.replaceChildren(
      element("span", "tracker-suit-symbol", suits[suit]),
      document.createTextNode(` ${t(suitKeys[suit])}`),
    );
    item.querySelector(".tracker-suit-count").textContent = t("cardCount", { count });
    const voidLine = item.querySelector(".tracker-suit-voids");
    const voidSeats = voids ? (voids[suit] || []) : [];
    if (voidSeats.length) {
      const names = voidSeats
        .map((seat) => state.players[seat])
        .filter(Boolean)
        .map(playerName)
        .join(locale === "zh" ? "、" : ", ");
      voidLine.textContent = t("trackerVoidPrefix", { names });
      voidLine.hidden = false;
    } else {
      voidLine.textContent = "";
      voidLine.hidden = true;
    }
    const cards = item.querySelector(".tracker-cards");
    if (!count) {
      cards.replaceChildren(element("span", "tracker-empty", t("suitExhausted")));
    } else {
      const chips = remainingRanks.map((rank) => {
        const card = { suit, rank };
        if (rank > 14) {
          const chip = inlineCard(card);
          chip.classList.add("tracker-joker");
          return chip;
        }
        const chip = element("span", "tracker-card", rankText(card));
        chip.classList.toggle("tracker-red", redCard(card));
        chip.classList.toggle("tracker-queen", suit === "s" && rank === 12);
        chip.title = cardLabel(card);
        return chip;
      });
      cards.replaceChildren(...chips);
    }
  }
  byId("tracker-total").textContent = t("cardCount", { count: total });
  trackerKey = key;
}

function renderSettings() {
  const form = byId("start-form");
  form.hidden = state.you !== 0 || !["lobby", "round_end", "match_end"].includes(state.phase);
  if (form.hidden) return;
  const key = `${state.code}:${state.phase}:${state.round}:${state.you}`;
  const limit = byId("score-limit");
  const capacity = byId("seat-capacity");
  const penaltySelect = byId("throw-penalty");
  const trackerSelect = byId("tracker-mode");
  const listedToggle = byId("setting-listed");
  const spectateHandsToggle = byId("setting-spectate-hands");
  if (key !== settingsKey) {
    limit.value = state.limit;
    settingsKey = key;
  }
  const upcoming = state.phase === "round_end" ? state.round + 1 : 1;
  const nextOffset = (upcoming - 1) % (state.capacity - 1) + 1;
  byId("next-pass").textContent = t("passPreview", {
    number: upcoming, description: passDescription(nextOffset, state.capacity),
  });
  const canEditMatchRules = state.phase !== "round_end";
  byId("limit-field").hidden = !canEditMatchRules;
  limit.disabled = !canEditMatchRules;
  byId("throw-penalty-field").hidden = !canEditMatchRules;
  byId("tracker-mode-field").hidden = !canEditMatchRules;
  byId("privacy-fields").hidden = !canEditMatchRules;
  penaltySelect.disabled = busy || !canEditMatchRules;
  trackerSelect.disabled = busy || !canEditMatchRules;
  listedToggle.disabled = busy || !canEditMatchRules;
  spectateHandsToggle.disabled = busy || !canEditMatchRules;
  if (!busy) {
    penaltySelect.value = String(state.throwPenalty ?? 0);
    trackerSelect.value = state.trackerMode || "cards";
    listedToggle.checked = state.listed !== false;
    spectateHandsToggle.checked = state.spectateHands !== false;
  }
  const lobby = state.phase === "lobby";
  byId("capacity-field").hidden = !lobby;
  byId("computer-actions").hidden = !lobby;
  const humans = state.players.filter((player) => !player.computer).length;
  for (const option of capacity.options) option.disabled = Number(option.value) < humans;
  capacity.disabled = busy;
  if (!busy) capacity.value = state.capacity;
  const empty = state.capacity - state.players.length;
  for (const button of document.querySelectorAll(".bot-add")) {
    button.disabled = busy || !empty;
  }
  const remove = byId("remove-computer");
  remove.hidden = !state.players.some((player) => player.computer);
  remove.disabled = busy;
  const start = byId("start-game");
  start.textContent = {
    lobby: empty ? t("fillDeal", { count: empty }) : t("deal"),
    round_end: t("nextDeal"), match_end: t("newMatch"),
  }[state.phase];
  start.disabled = busy;
}

function renderTable() {
  const waiting = state.phase === "lobby" || state.phase === "pass";
  byId("lobby-center").hidden = !waiting;
  byId("trick-center").hidden = waiting;
  if (waiting) {
    renderSeats();
    const count = state.players.length;
    const submitted = state.players.filter((player) => player.passed).length;
    byId("table-title").textContent = state.phase === "lobby"
      ? t("occupancy", { count, capacity: state.capacity })
      : passDescription(state.passOffset, state.capacity);
    byId("table-description").textContent = state.phase === "lobby"
      ? count < state.capacity ? t("openSeats", { count: state.capacity - count }) : t("waitForHost")
      : t("passProgress", { ready: submitted, count });
    const lobbyRules = byId("lobby-rules");
    if (lobbyRules) {
      lobbyRules.hidden = state.phase !== "lobby";
      if (!lobbyRules.hidden) lobbyRules.replaceChildren(...buildRuleTags());
    }
    return;
  }
  const finished = state.phase === "match_end";
  const settled = state.phase === "round_end" || finished;
  const last = !state.plays.length ? state.lastTrick : null;
  renderSeats(last?.plays || state.plays, last?.winner);
  byId("trick-title").textContent = t(
    finished ? "matchEnd" : settled ? "dealEnd" : "trickNumber", { number: last?.number ?? state.trickNumber },
  );
  const heartState = byId("heart-state");
  heartState.textContent = t(state.heartsBroken ? "heartsBroken" : "heartsClosed");
  heartState.classList.toggle("broken", state.heartsBroken);
  const result = byId("trick-result");
  result.hidden = !last;
  let summary = last ? t("trickWinner", { name: playerName(state.players[last.winner]), points: last.points }) : "";
  if (settled && state.shooter !== null) summary = t("shotMoon", { name: playerName(state.players[state.shooter]) });
  result.textContent = summary;
  const earlyEndBanner = byId("early-end-banner");
  const showEarlyEnd = Boolean(settled && state.earlyEnd);
  earlyEndBanner.hidden = !showEarlyEnd;
  if (showEarlyEnd) earlyEndBanner.textContent = t("earlyEndNote");
  const challenge = byId("challenge");
  challenge.hidden = !state.challenge;
  if (state.challenge) {
    const { seat, forced, penalty = 0 } = state.challenge;
    challenge.replaceChildren(...localizedParts(penalty > 0 ? "throwFailedPenalty" : "throwFailed", {
      name: playerName(state.players[seat]), forced: inlineCards([forced]), penalty,
    }));
  }
}

function renderHistory(entries) {
  historyEntries = entries;
  const content = byId("history-content");
  if (!entries.length) {
    content.replaceChildren(element("p", "history-note", t("noHistory")));
    return;
  }
  const records = entries.map((entry) => {
    const item = element("article", "history-entry");
    item.append(
      element("h3", "", t("historyTrick", { deal: entry.round, trick: entry.number })),
      element("p", "history-result", t("trickWinner", { name: playerName(state.players[entry.winner]), points: entry.points })),
    );
    for (const play of entry.plays) {
      const row = element("div", "history-play");
      const cards = element("span", "history-cards");
      cards.append(...play.cards.map(inlineCard));
      row.append(element("span", "", playerName(state.players[play.seat])), cards);
      item.append(row);
    }
    return item;
  });
  if (entries.length === 100) records.unshift(element("p", "history-note", t("historyLimit")));
  const offset = content.scrollTop;
  const height = content.scrollHeight;
  content.replaceChildren(...records);
  if (offset > 0) content.scrollTop = offset + content.scrollHeight - height;
}

async function refreshHistory() {
  if (!state || !byId("game-history").open || historyFlight || historyVersion === state.historyVersion) return;
  if (!state.historyVersion) {
    historyVersion = state.historyVersion;
    renderHistory([]);
    return;
  }
  const current = session;
  historyFlight = current;
  try {
    const path = current.spectator ? `/${current.code}/spectate/history` : `/${current.code}/history`;
    const data = await request(path, current.spectator ? {} : { token: current.token });
    if (current !== session) return;
    renderHistory(data.entries);
    historyVersion = data.version;
  } catch {
    if (current === session) {
      byId("history-content").replaceChildren(element("p", "history-note", t("historyError")));
    }
    return;
  } finally {
    if (historyFlight === current) historyFlight = undefined;
  }
  if (state.historyVersion > historyVersion) refreshHistory();
}

function canSelect() {
  if (state.spectator || state.you === null) return false;
  if (state.players[state.you].autoplay) return false;
  return (state.phase === "pass" && !state.passed) || (state.phase === "play" && state.turn === state.you);
}

function renderHandControls() {
  if (state.spectator || state.you === null) return;
  const passing = state.phase === "pass";
  const active = canSelect();
  const count = selected.size;
  const needed = passing ? 3 : state.plays[0]?.cards.length;
  const play = byId("play");
  const autoplay = byId("autoplay");
  autoplay.textContent = t(state.players[state.you].autoplay ? "cancelAutoplay" : "autoplay");
  autoplay.disabled = busy;
  byId("suggest").hidden = !manualTurn || manualTurn.discards > 0 || !state.hint.length;
  byId("suggest").disabled = busy || Boolean(manualTurn?.loading);
  play.hidden = !state.hand.length;
  play.textContent = passing ? t("confirmPass", { count }) : count
    ? t("playCards", { cards: t("cardCount", { count }) }) : t("play");
  play.disabled = busy || !active || !count || (needed !== undefined && count !== needed);
  for (const card of byId("hand").querySelectorAll(".hand-card")) {
    const id = Number(card.dataset.id);
    const pressed = selected.has(id);
    const locked = Boolean(manualTurn?.locked.has(id));
    card.classList.toggle("selected", pressed);
    card.classList.toggle("locked", locked);
    card.setAttribute("aria-pressed", String(pressed));
    card.disabled = !active || locked;
  }
}

function renderHand() {
  const zone = byId("hand-zone");
  if (state.spectator || state.you === null) {
    zone.hidden = true;
    return;
  }
  zone.hidden = false;
  const hasHand = state.hand.length > 0;
  zone.classList.toggle("empty-hand", !hasHand);
  byId("hand-details").hidden = !hasHand;
  byId("hand-count").textContent = hasHand ? t("cardCount", { count: state.hand.length }) : "";
  const rail = byId("hand");
  rail.hidden = !hasHand;
  const received = byId("received");
  received.hidden = !hasHand || !state.received.length;
  if (!hasHand) return;
  const lead = state.plays[0]?.cards;
  let prompt;
  const autoplay = state.players[state.you].autoplay;
  if (state.phase === "pass" && autoplay && !state.passed) {
    prompt = t("autoplayPassing");
  } else if (state.phase === "pass") {
    const receiver = state.players[(state.you + state.passOffset) % state.capacity];
    const direction = passDirection(state.passOffset, state.capacity);
    prompt = state.passed ? t("passedWaiting") : t("passTo", { name: playerName(receiver), direction });
  } else if (state.turn !== state.you) {
    prompt = t("someoneTurn", { name: playerName(state.players[state.turn]) });
  } else if (autoplay) {
    prompt = t("autoplayPlaying");
  } else if (manualTurn?.discards) {
    const cards = t("cardCount", { count: manualTurn.discards });
    prompt = t(manualTurn.locked.size ? "lockedFollowTurn" : "discardTurn", { cards });
  } else if (lead) {
    prompt = t("followTurn", { suit: t(suitKeys[lead[0].suit]), cards: t("cardCount", { count: lead.length }) });
  } else {
    prompt = t("leadTurn");
  }
  const turnPrompt = byId("turn-prompt");
  if (turnPrompt.textContent !== prompt) turnPrompt.textContent = prompt;
  if (state.received.length) {
    received.replaceChildren(...localizedParts("received", {
      name: playerName(state.players[state.receiveFrom]), cards: inlineCards(state.received),
    }));
  }
  const key = `${locale}:${state.hand.map((card) => card.id)}:${state.received.map((card) => card.id)}`;
  if (key !== handKey) {
    const incoming = new Set(state.received.map((card) => card.id));
    const groups = new Map();
    for (const card of state.hand) {
      let group = groups.get(card.suit);
      if (!group) {
        group = element("div", "hand-suit");
        group.setAttribute("role", "group");
        group.setAttribute("aria-label", t(suitKeys[card.suit]));
        groups.set(card.suit, group);
      }
      const node = element("button", "hand-card");
      node.type = "button";
      node.dataset.id = card.id;
      node.setAttribute("aria-label", cardLabel(card));
      node.classList.toggle("red", redCard(card));
      node.classList.toggle("received-card", incoming.has(card.id));
      node.append(cardFace(card));
      group.append(node);
    }
    rail.replaceChildren(...groups.values());
    handKey = key;
  }
}

function renderRoomActions() {
  const leave = byId("leave");
  const spectating = Boolean(state.spectator);
  leave.textContent = t(!spectating && state.phase === "lobby" ? "leave" : "home");
  leave.disabled = busy;
  byId("invite").textContent = t(inviteCopied ? "copied" : spectating ? "copySpectateLink" : "copyInvite");
  const fallbackLabel = byId("invite-fallback").querySelector("label");
  if (fallbackLabel) fallbackLabel.textContent = t(spectating ? "spectateLink" : "inviteLink");
}

function renderSpectatorHands() {
  const zone = byId("spectator-hands-zone");
  const visible = Boolean(
    state.spectator
    && state.spectateHands
    && Array.isArray(state.spectatorHands)
    && ["pass", "play"].includes(state.phase),
  );
  zone.hidden = !visible;
  if (!visible) return;
  const key = `${locale}:${state.phase}:${state.turn}:${state.spectatorHands.map((h) => h.map((c) => c.id).join(",")).join("|")}`;
  if (key === spectatorHandsKey) return;
  const grid = byId("spectator-hands");
  const panels = state.players.map((player, seat) => {
    const cards = state.spectatorHands[seat] || [];
    const cardBox = element("article", `spectator-hand-card${seat === state.turn ? " active" : ""}`);
    const head = element("div", "spectator-hand-head");
    const title = element("strong", "", playerName(player));
    title.title = title.textContent;
    head.append(title, element("span", "spectator-hand-count", t("cardCount", { count: cards.length })));
    const body = element("div", "spectator-hand-cards");
    const groups = new Map();
    for (const card of cards) {
      let group = groups.get(card.suit);
      if (!group) {
        group = element("div", "spectator-suit-group");
        groups.set(card.suit, group);
      }
      const face = cardFace(card);
      face.classList.add("small-card", "spectator-card");
      face.classList.toggle("red", redCard(card));
      group.append(face);
    }
    body.append(...groups.values());
    cardBox.append(head, body);
    return cardBox;
  });
  grid.replaceChildren(...panels);
  spectatorHandsKey = key;
}

function renderRoom() {
  byId("home").hidden = true;
  byId("room").hidden = false;
  byId("room").classList.toggle("lobby", state.phase === "lobby");
  byId("room-title").textContent = state.code;
  byId("spectator-badge").hidden = !state.spectator;
  byId("room-kicker").textContent = t(state.round ? "dealNumber" : "onlineTable", { number: state.round });
  renderRoomActions();
  renderScore();
  renderTracker();
  renderSettings();
  renderTable();
  renderHand();
  renderSpectatorHands();
  renderHandControls();
  refreshHistory();
}

function ruleCards(list) {
  const wrap = element("span", "rule-cards");
  for (const [suit, rank] of list) {
    const card = { suit, rank };
    const face = cardFace(card);
    face.classList.add("small-card", "rule-card");
    face.classList.toggle("red", redCard(card));
    wrap.append(face);
  }
  return wrap;
}

function renderRules() {
  const body = byId("rules-body");
  if (!body) return;

  const summary = element("div", "rules-summary");
  for (const key of ["rulesPillDeck", "rulesPillGoal", "rulesPillTrick"]) {
    summary.append(element("span", "rule-pill", t(key)));
  }

  function makeMiniRow(roleKey, cards, tagKey, win = false) {
    const line = element("div", `rule-row${win ? " win" : ""}`);
    line.append(
      element("span", "rule-role", t(roleKey)),
      ruleCards(cards),
      element("span", `rule-tag${win ? " win" : ""}`, t(tagKey)),
    );
    return line;
  }

  function makeDemoStrip(items) {
    const demo = element("div", "rule-follow-demo");
    for (const item of items) {
      const chip = element("div", `rule-demo-chip${item.kind ? ` ${item.kind}` : ""}`);
      chip.append(element("span", "rule-demo-label", t(item.label)));
      if (item.cards) chip.append(ruleCards(item.cards));
      if (item.text) chip.append(element("span", "rule-demo-text", t(item.text)));
      demo.append(chip);
    }
    return demo;
  }

  // 1. Game flow (3 visual cards: pass rotation, opening club 2, sample trick)
  const dealSection = element("section", "rule-section");
  dealSection.append(
    element("h3", "", t("rulesDealTitle")),
    element("p", "rule-desc", t("rulesDealShort")),
  );
  const flowGrid = element("div", "rule-flow-grid");

  const passBox = element("div", "rule-visual-box");
  passBox.append(element("span", "rule-box-title", t("rulesFlowPassTitle")));
  const passFlow = element("div", "rule-pass-flow");
  ["rulesPassStep1", "rulesPassStep2", "rulesPassStep3"].forEach((key, idx) => {
    passFlow.append(element("span", "rule-flow-badge", t(key)));
    if (idx < 2) passFlow.append(element("span", "rule-arrow", "→"));
  });
  passBox.append(passFlow);

  const openBox = element("div", "rule-visual-box");
  openBox.append(element("span", "rule-box-title", t("rulesFlowOpenTitle")));
  const openRow = element("div", "rule-inline-visual");
  openRow.append(ruleCards([["c", 2]]), element("span", "rule-arrow", "→"), element("span", "rule-mini-note", t("rulesOpeningLead")));
  openBox.append(openRow);

  const trickBox = element("div", "rule-visual-box rule-visual-wide");
  trickBox.append(element("span", "rule-box-title", t("rulesFlowTrickTitle")));
  const trickStrip = element("div", "rule-trick-strip");
  trickStrip.append(
    element("span", "rule-mini-chip", t("rulesRoleLead")),
    ruleCards([["c", 2]]),
    element("span", "rule-arrow", "→"),
    element("span", "rule-mini-chip", t("rulesRoleA")),
    ruleCards([["c", 9]]),
    element("span", "rule-arrow", "→"),
    element("span", "rule-mini-chip win", t("rulesRoleB")),
    ruleCards([["c", 12]]),
    element("span", "rule-tag win", t("rulesFlowTrickWin")),
  );
  trickBox.append(trickStrip);

  flowGrid.append(passBox, openBox, trickBox);
  dealSection.append(flowGrid);

  // 2. Mandatory Follow Rules (each of the 3 rules has its own visual card example!)
  const mustFollowSection = element("section", "rule-section");
  mustFollowSection.append(element("h3", "", t("rulesMustFollowTitle")));
  const obligationList = element("div", "rule-obligations");

  const ob1 = element("div", "rule-obligation");
  ob1.append(
    element("strong", "", t("rulesFollowSuitTitle")),
    makeDemoStrip([
      { label: "rulesFollowExLead", cards: [["s", 8], ["s", 8]] },
      { label: "rulesFollowExHand", cards: [["s", 5], ["h", 14], ["d", 13]] },
      { label: "rulesSuitOk", cards: [["s", 5], ["h", 14]], kind: "ok" },
      { label: "rulesSuitNo", cards: [["h", 14], ["d", 13]], kind: "bad" },
    ]),
  );

  const ob2 = element("div", "rule-obligation");
  ob2.append(
    element("strong", "", t("rulesFollowPairTitle")),
    makeDemoStrip([
      { label: "rulesFollowExLead", cards: [["s", 3], ["s", 3], ["s", 4], ["s", 4]] },
      { label: "rulesFollowExHand", cards: [["s", 5], ["s", 6], ["s", 8], ["s", 8], ["s", 10], ["s", 10]] },
      { label: "rulesFollowExOk", cards: [["s", 8], ["s", 8], ["s", 10], ["s", 10]], kind: "ok" },
      { label: "rulesFollowExNo", cards: [["s", 8], ["s", 8], ["s", 5], ["s", 6]], kind: "bad" },
    ]),
    element("p", "rule-subnote", t("rulesJokerTractorNote")),
    makeDemoStrip([
      { label: "rulesJokerTractorBoth", cards: [["h", 15], ["h", 15], ["h", 16], ["h", 16]], kind: "accent" },
      { label: "rulesJokerTractorAce", cards: [["h", 14], ["h", 14], ["h", 15], ["h", 15]], kind: "accent" },
    ]),
  );

  const ob3 = element("div", "rule-obligation");
  ob3.append(element("strong", "", t("rulesBreakHeartTitle")));
  const heartFlow = element("div", "rule-throw-flow");
  const h1 = element("div", "rule-demo-chip bad");
  h1.append(element("span", "rule-demo-label", t("rulesHeartLocked")), ruleCards([["h", 4]]));
  const h2 = element("div", "rule-demo-chip");
  h2.append(element("span", "rule-demo-label", t("rulesHeartBreak")), ruleCards([["h", 9]]));
  const h3 = element("div", "rule-demo-chip ok");
  h3.append(element("span", "rule-demo-label", t("rulesHeartOpen")), ruleCards([["h", 4]]));
  heartFlow.append(h1, element("span", "rule-arrow", "→"), h2, element("span", "rule-arrow", "→"), h3);
  ob3.append(heartFlow);

  obligationList.append(ob1, ob2, ob3);
  mustFollowSection.append(obligationList);

  // 3. Ranks & Hand strength (visual rank strip + hand-type ladder + 2 mini examples)
  const rankSection = element("section", "rule-section");
  rankSection.append(
    element("h3", "", t("rulesRanksTitle")),
    element("p", "rule-desc", t("rulesRanksLead")),
  );

  const stripWrap = element("div", "rule-ladder-wrap");
  stripWrap.append(element("div", "rule-ladder-caption", t("rulesRankStripLabel")));
  const strip = element("div", "rule-rank-strip");
  const rankSequence = [
    ["s", 2], ["s", 3], null, ["s", 9], ["s", 10], ["s", 11], ["s", 12], ["s", 13], ["s", 14], ["h", 15], ["h", 16],
  ];
  rankSequence.forEach((entry, idx) => {
    if (entry === null) {
      strip.append(element("span", "rule-ellipsis", "…"));
    } else {
      const card = { suit: entry[0], rank: entry[1] };
      const face = cardFace(card);
      face.classList.add("small-card", "rule-card", "rule-rank-chip");
      face.classList.toggle("red", redCard(card));
      strip.append(face);
    }
    if (idx < rankSequence.length - 1 && entry !== null && rankSequence[idx + 1] !== null) {
      strip.append(element("span", "rule-lt-sm", "<"));
    }
  });
  stripWrap.append(strip);

  const ladderWrap = element("div", "rule-ladder-wrap");
  ladderWrap.append(element("div", "rule-ladder-caption", t("rulesLadderHint")));
  const ladder = element("div", "rule-ladder");
  const rungs = [
    { label: "rulesStepDiscard", cards: [["d", 14], ["d", 13]], tone: "weak" },
    { label: "rulesStepTractor", cards: [["s", 3], ["s", 3], ["s", 4], ["s", 4]], tone: "normal" },
    { label: "rulesStepPair", cards: [["s", 12], ["s", 12]], tone: "normal" },
    { label: "rulesStepSingle", cards: [["s", 5]], tone: "strong" },
    { label: "rulesStepJoker", cards: [["h", 15], ["h", 16]], tone: "top" },
  ];
  rungs.forEach((rung, idx) => {
    const item = element("div", `rule-rung ${rung.tone}`);
    item.append(ruleCards(rung.cards), element("span", "rule-rung-label", t(rung.label)));
    ladder.append(item);
    if (idx < rungs.length - 1) ladder.append(element("span", "rule-lt", "<"));
  });
  ladderWrap.append(ladder);

  const miniPairGrid = element("div", "rule-mini-grid");
  const tieCase = element("article", "rule-case");
  tieCase.append(
    element("h4", "", t("rulesMiniTieTitle")),
    element("div", "rule-case-rows"),
  );
  tieCase.lastChild.append(
    makeMiniRow("rulesRoleA", [["s", 12]], "rulesMiniTieFirst", false),
    makeMiniRow("rulesRoleB", [["s", 12]], "rulesMiniTieLater", true),
  );
  const jokerCase = element("article", "rule-case");
  jokerCase.append(
    element("h4", "", t("rulesMiniJokerTitle")),
    element("div", "rule-case-rows"),
  );
  jokerCase.lastChild.append(
    makeMiniRow("rulesMiniJokerLead", [["s", 14]], "rulesStepSingle", false),
    makeMiniRow("rulesRoleA", [["h", 16]], "rulesMiniJokerWin", true),
  );
  const jokerPairCase = element("article", "rule-case rule-case-wide");
  jokerPairCase.append(
    element("h4", "", t("rulesMiniJokerPairTitle")),
    element("div", "rule-case-rows"),
  );
  jokerPairCase.lastChild.append(
    makeMiniRow("rulesRoleLead", [["s", 3], ["s", 3]], "rulesStepPair", false),
    makeMiniRow("rulesRoleA", [["h", 16], ["h", 16]], "rulesMiniJokerPairSmall", false),
    makeMiniRow("rulesRoleB", [["s", 5], ["h", 15]], "rulesMiniJokerSingleWin", true),
  );
  miniPairGrid.append(tieCase, jokerCase, jokerPairCase);

  rankSection.append(stripWrap, ladderWrap, miniPairGrid);

  // 4. Multi-card comparison examples (3 crisp visual cases!)
  const followSection = element("section", "rule-section");
  followSection.append(
    element("h3", "", t("rulesFollowTitle")),
    element("p", "rule-desc", t("rulesFollow")),
  );
  const examples = element("div", "rule-examples");
  const cases = [
    {
      title: "rulesEx1Title",
      rows: [
        ["rulesRoleLead", [["s", 2], ["s", 2], ["s", 3], ["s", 3]], "rulesBadgeTractor", false],
        ["rulesRoleA", [["s", 4], ["s", 5], ["s", 9], ["s", 9]], "rulesBadgeOnePair", false],
        ["rulesRoleB", [["s", 3], ["s", 4], ["d", 5], ["d", 6]], "rulesBadgeNoPair", true],
      ],
    },
    {
      title: "rulesEx2Title",
      rows: [
        ["rulesRoleLead", [["s", 2], ["s", 2], ["s", 3], ["s", 3]], "rulesBadgeTractor", false],
        ["rulesRoleA", [["s", 12], ["s", 12], ["d", 5], ["d", 6]], "rulesBadgeNoSingle", false],
        ["rulesRoleB", [["s", 4], ["s", 5], ["s", 9], ["s", 9]], "rulesBadgeSingle5", false],
        ["rulesRoleC", [["s", 4], ["s", 13], ["s", 8], ["s", 8]], "rulesBadgeSingleK", true],
      ],
    },
    {
      title: "rulesEx3Title",
      rows: [
        ["rulesRoleLead", [["c", 4], ["c", 5]], "rulesBadgeTwoSingles", false],
        ["rulesRoleA", [["s", 12], ["s", 12]], "rulesBadgeDiscardPts", false],
        ["rulesRoleB", [["c", 13], ["c", 13]], "rulesBadgeAsSingle", true],
      ],
    },
  ];
  for (const item of cases) {
    const box = element("article", "rule-case");
    box.append(element("h4", "", t(item.title)));
    const list = element("div", "rule-case-rows");
    for (const [role, cards, tag, win] of item.rows) {
      list.append(makeMiniRow(role, cards, tag, win));
    }
    box.append(list);
    examples.append(box);
  }
  followSection.append(examples);

  // 5. Throws (success + failure visual diagram)
  const throwSection = element("section", "rule-section");
  throwSection.append(
    element("h3", "", t("rulesThrowTitle")),
    element("p", "rule-desc", t("rulesThrow")),
  );
  const throwFlow = element("div", "rule-throw-flow");
  const tLead = element("div", "rule-throw-step");
  tLead.append(element("span", "rule-throw-label", t("rulesThrowLead")), ruleCards([["s", 3], ["s", 3], ["s", 4], ["s", 4], ["s", 6], ["s", 6]]));
  const tBranches = element("div", "rule-throw-branches");
  const tOk = element("div", "rule-demo-chip ok");
  tOk.append(element("span", "rule-demo-label", t("rulesThrowPassLabel")), element("span", "rule-demo-text", t("rulesThrowPassRes")));
  const tFail = element("div", "rule-throw-fail");
  const tChall = element("div", "rule-demo-chip bad");
  tChall.append(element("span", "rule-demo-label", t("rulesThrowChallenge")), ruleCards([["s", 5], ["s", 5]]));
  const tForce = element("div", "rule-demo-chip accent");
  tForce.append(element("span", "rule-demo-label", t("rulesThrowForced")), ruleCards([["s", 6]]));
  tFail.append(tChall, element("span", "rule-arrow", "→"), tForce);
  tBranches.append(tOk, tFail);
  throwFlow.append(tLead, element("span", "rule-arrow", "→"), tBranches);
  throwSection.append(throwFlow);

  // 6. Scoring (3 visual card tiles + 3 visual settlement chips)
  const scoreSection = element("section", "rule-section");
  scoreSection.append(element("h3", "", t("rulesScoreTitle")));
  const scoreGrid = element("div", "rule-score-grid");
  const scoreItems = [
    { cards: [["h", 14], ["h", 10]], label: "rulesScoreHeart", val: "rulesScoreHeartVal" },
    { cards: [["s", 12], ["s", 12]], label: "rulesScoreQueen", val: "rulesScoreQueenVal", hot: true },
    { cards: [["h", 15], ["h", 16]], label: "rulesScoreJoker", val: "rulesScoreJokerVal" },
  ];
  for (const item of scoreItems) {
    const tile = element("div", `rule-score-tile${item.hot ? " hot" : ""}`);
    tile.append(
      ruleCards(item.cards),
      element("span", "rule-score-label", t(item.label)),
      element("strong", "rule-score-val", t(item.val)),
    );
    scoreGrid.append(tile);
  }
  const scoreExamples = element("div", "rule-score-examples");
  for (const [titleKey, descKey, highlight] of [
    ["rulesScoreExEarlyTitle", "rulesScoreExEarlyDesc", false],
    ["rulesScoreExMoonTitle", "rulesScoreExMoonDesc", true],
    ["rulesScoreExEndTitle", "rulesScoreExEndDesc", false],
  ]) {
    const box = element("div", `rule-score-ex${highlight ? " accent" : ""}`);
    box.append(element("strong", "", t(titleKey)), element("span", "", t(descKey)));
    scoreExamples.append(box);
  }
  scoreSection.append(scoreGrid, scoreExamples);

  body.replaceChildren(
    summary, dealSection, mustFollowSection, rankSection, followSection, throwSection, scoreSection,
  );
}

function renderLanguage() {
  translateDocument();
  renderBotElos();
  renderRules();
  renderEntry();
  connectionStatus(connected);
  for (const option of byId("seat-capacity").options) {
    option.textContent = t("capacityOption", { count: Number(option.value) });
  }
  if (state) {
    if (historyEntries) renderHistory(historyEntries);
    renderRoom();
  }
  for (const [id, issue] of shownErrors) showError(id, issue);
}

async function action(name, data, onSuccess) {
  if (!session || busy) return;
  const current = session;
  busy = true;
  showError("room-error");
  renderSettings();
  renderHandControls();
  renderRoomActions();
  try {
    const next = await request(`/${current.code}/${name}`, { token: current.token, data });
    if (session !== current) return;
    if (onSuccess) onSuccess();
    else {
      connectionStatus(true);
      acceptState(next);
    }
  } catch (error) {
    if (session === current) showError("room-error", error);
  } finally {
    if (session === current) {
      busy = false;
      renderRoomActions();
      renderSettings();
      renderHandControls();
    }
  }
}

byId("entry-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (entryBusy) return;
  const name = byId("nickname").value.trim();
  const code = byId("room-code").value.trim().toUpperCase();
  const spectating = event.submitter?.value === "spectate";
  const joining = !spectating && (event.submitter?.value === "join" || byId("create-room").hidden);
  if (!spectating && !name) {
    showError("entry-error", "enterNickname");
    byId("nickname").focus();
    return;
  }
  if ((joining || spectating) && !roomPattern.test(code)) {
    showError("entry-error", "badRoomCode");
    byId("room-code").focus();
    return;
  }
  showError("entry-error");
  entryBusy = true;
  byId("join-room").disabled = true;
  byId("spectate-room").disabled = true;
  byId("create-room").disabled = true;
  renderRoomList();
  try {
    if (spectating) {
      const initial = await request(`/${code}/spectate`);
      openSpectate(code, initial);
    } else {
      const token = joining ? storedSession(code) : null;
      if (token) {
        openRoom(code, token);
      } else {
        const data = joining
          ? { name }
          : {
              name,
              listed: byId("create-listed").checked,
              spectateHands: byId("create-spectate-hands").checked,
            };
        const result = await request(joining ? `/${code}/join` : "", { data });
        sessionStorage.setItem("two-heart:nickname", name);
        openRoom(result.state.code, result.token, result.state);
      }
    }
  } catch (error) {
    showError("entry-error", error);
  } finally {
    entryBusy = false;
    byId("join-room").disabled = false;
    byId("spectate-room").disabled = false;
    byId("create-room").disabled = false;
    renderRoomList();
  }
});

byId("refresh-rooms").addEventListener("click", loadActiveRooms);
byId("room-list").addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-spectate-code]");
  if (!button || entryBusy) return;
  const code = button.dataset.spectateCode;
  if (!roomPattern.test(code)) return;
  showError("entry-error");
  entryBusy = true;
  byId("join-room").disabled = true;
  byId("spectate-room").disabled = true;
  byId("create-room").disabled = true;
  renderRoomList();
  try {
    const initial = await request(`/${code}/spectate`);
    openSpectate(code, initial);
  } catch (error) {
    showError("entry-error", error);
    loadActiveRooms();
  } finally {
    entryBusy = false;
    byId("join-room").disabled = false;
    byId("spectate-room").disabled = false;
    byId("create-room").disabled = false;
    renderRoomList();
  }
});

byId("room-code").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    byId("entry-form").requestSubmit(byId("join-room"));
  }
});
byId("clear-invite").addEventListener("click", () => showHome());
byId("resume-room").addEventListener("click", () => {
  const code = sessionStorage.getItem("two-heart:last-room");
  if (code && storedSession(code)) openRoom(code, storedSession(code));
});
byId("open-rules").addEventListener("click", () => byId("rules").showModal());
byId("language").addEventListener("change", (event) => {
  if (!supportedLocales.includes(event.target.value)) return;
  locale = event.target.value;
  saveLocale();
  renderLanguage();
});
byId("game-history").open = matchMedia("(min-width: 1100px)").matches;
byId("game-history").addEventListener("toggle", refreshHistory);
byId("seat-capacity").addEventListener("change", (event) => {
  action("capacity", { capacity: Number(event.target.value) });
});
byId("throw-penalty").addEventListener("change", (event) => {
  action("settings", { throwPenalty: Number(event.target.value) });
});
byId("tracker-mode").addEventListener("change", (event) => {
  action("settings", { trackerMode: event.target.value });
});
byId("setting-listed").addEventListener("change", (event) => {
  action("settings", { listed: event.target.checked });
});
byId("setting-spectate-hands").addEventListener("change", (event) => {
  action("settings", { spectateHands: event.target.checked });
});
for (const button of document.querySelectorAll(".bot-add")) {
  button.addEventListener("click", () => action("addbot", { level: button.dataset.botLevel }));
}
byId("remove-computer").addEventListener("click", () => action("removebot", {}));
byId("start-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const payload = {
    limit: state.phase === "round_end" ? state.limit : Number(byId("score-limit").value),
    fill: state.phase === "lobby",
  };
  if (state.phase !== "round_end") {
    payload.throwPenalty = Number(byId("throw-penalty").value);
    payload.trackerMode = byId("tracker-mode").value;
    payload.listed = byId("setting-listed").checked;
    payload.spectateHands = byId("setting-spectate-hands").checked;
  }
  action("start", payload);
});
byId("autoplay").addEventListener("click", () => {
  if (!state || state.spectator || state.you === null) return;
  action("autoplay", { enabled: !state.players[state.you].autoplay });
});
byId("leave").addEventListener("click", () => {
  if (busy || !state) return;
  if (!state.spectator && state.phase === "lobby") {
    action("leave", {}, () => {
      forgetSession(session.code);
      showHome();
    });
  } else {
    showHome();
  }
});
byId("invite").addEventListener("click", async () => {
  const current = session;
  const url = String(roomLink(current.code, Boolean(current.spectator)));
  try {
    await navigator.clipboard.writeText(url);
    if (session === current) {
      inviteCopied = true;
      byId("invite").textContent = t("copied");
    }
  } catch {
    if (session !== current) return;
    const field = byId("invite-url");
    byId("invite-fallback").hidden = false;
    field.value = url;
    field.focus();
    field.select();
    if (document.execCommand("copy")) {
      inviteCopied = true;
      byId("invite").textContent = t("copied");
      byId("invite-fallback").hidden = true;
      byId("invite").focus();
    }
  }
});
byId("hand").addEventListener("click", (event) => {
  const card = event.target.closest("button[data-id]");
  if (!card || !canSelect() || busy) return;
  const id = Number(card.dataset.id);
  if (manualTurn?.locked.has(id)) return;
  if (selected.has(id)) selected.delete(id);
  else selected.add(id);
  showError("room-error");
  renderHandControls();
});
byId("suggest").addEventListener("click", async () => {
  const turn = manualTurn;
  if (!turn || busy || turn.discards || turn.loading) return;
  if (!turn.options) {
    const previous = [...selected];
    turn.loading = true;
    renderHandControls();
    try {
      const { turnRevision, options } = await request(`/${session.code}/suggest`, { token: session.token });
      if (manualTurn !== turn || state.turnRevision !== turnRevision) return;
      turn.options = options;
      if (selected.size !== previous.length || previous.some((id) => !selected.has(id))) return;
    } catch (error) {
      if (manualTurn === turn) showError("room-error", error);
      return;
    } finally {
      turn.loading = false;
      if (manualTurn === turn) renderHandControls();
    }
  }
  if (busy || !turn.options.length) return;
  const cards = turn.options[turn.index];
  turn.index = (turn.index + 1) % turn.options.length;
  selected = new Set(cards);
  const card = byId("hand").querySelector(`[data-id="${cards[0]}"]`);
  card?.scrollIntoView({ block: "nearest", inline: "nearest" });
  showError("room-error");
  renderHandControls();
});
byId("play").addEventListener("click", () => {
  action(state.phase === "pass" ? "pass" : "play", {
    cards: [...selected],
    revision: state.revision,
  });
});

const params = new URLSearchParams(location.search);
const code = params.get("room")?.toUpperCase();
const invited = roomPattern.test(code || "") ? code : "";
const spectating = params.get("spectate") === "1";
renderLanguage();
showHome(invited);
loadServerInfo();
if (invited && spectating) openSpectate(invited);
else if (invited && storedSession(invited)) openRoom(invited, storedSession(invited));
