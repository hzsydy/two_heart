"use strict";

const supportedLocales = ["zh", "en"];
const languageKey = "two-heart:language";
// Each entry lists Simplified Chinese, then English.
const messages = {
  title: ["双副红心 · 联机牌桌", "Two-Deck Hearts · Online"],
  description: ["和朋友同桌打双副红心，3 至 7 人在线游玩。", "Play Two-Deck Hearts online with friends or bots. For 3–7 players."],
  gameName: ["双副红心", "Two-Deck Hearts"],
  language: ["语言", "Language"],
  rules: ["游戏规则", "Rules"],
  introPlayers: ["双副牌 · 3–7 人联机", "Two decks · 3–7 players"],
  introDescription: ["红心计分，黑桃 Q 值 13 分。每一墩都要想办法避开分牌。", "Hearts score 1 point each. The queen of spades scores 13. Keep your score low."],
  entry: ["入座", "Take a seat"],
  entryDescription: ["和朋友联机，也可以加入电脑玩家。", "Play with friends or add bots."],
  aiVersionRL: ["电脑 AI：{version}（3–7 人统一强化学习 · Iter {iter} / {games} 局训练）", "Bot AI: {version} (3–7P unified RL · Iter {iter} / {games} games)"],
  aiVersionHeuristic: ["电脑 AI：{version}（经典启发式）", "Bot AI: {version} (Classic heuristic)"],
  joinTitle: ["加入房间", "Join room"],
  invited: ["房间 {code} · 输入昵称后入座。", "Room {code} · Enter a nickname to join."],
  nickname: ["你的昵称", "Your nickname"],
  nicknamePlaceholder: ["输入昵称", "Enter a nickname"],
  create: ["创建房间", "Create room"],
  orJoin: ["或加入已有房间", "Or join an existing room"],
  roomCode: ["房间码", "Room code"],
  roomCodePlaceholder: ["6 位房间码", "6-character code"],
  join: ["加入", "Join"],
  home: ["返回大厅", "Back to lobby"],
  resume: ["返回房间 {code}", "Return to room {code}"],
  onlineTable: ["联机牌桌", "Online table"],
  table: ["牌桌", "Table"],
  board: ["桌面", "Playing surface"],
  room: ["房间", "Room"],
  online: ["已连接", "Connected"],
  reconnecting: ["正在重连", "Reconnecting"],
  copyInvite: ["复制邀请", "Copy invite"],
  copied: ["已复制", "Copied"],
  inviteLink: ["邀请链接", "Invite link"],
  history: ["游戏记录", "Game history"],
  completedTricks: ["已结束的墩", "Completed tricks"],
  cardTracker: ["记牌器", "Card tracker"],
  trackerNote: ["场上未出牌（含手牌），点花色展开", "Unplayed (all hands) · click suit"],
  remainingBySuit: ["各花色剩余张数", "Remaining cards by suit"],
  suitExhausted: ["无", "None"],
  score: ["记分板", "Scoreboard"],
  player: ["玩家", "Player"],
  dealScore: ["本局", "Deal"],
  dealAdded: ["本局加分", "Added"],
  total: ["总分", "Total"],
  scoreLimit: ["结束分数", "Score limit"],
  endsAt: ["{limit} 分结束", "Ends at {limit}"],
  capacity: ["牌桌人数", "Table size"],
  capacityOption: ["{count} 人", "{count} players"],
  addBots: ["加入 {count} 位电脑", "Add {count} bots"],
  addBot: ["加入电脑", "Add bot"],
  removeBot: ["移除电脑", "Remove bot"],
  botName: ["电脑 {number}", "Bot {number}"],
  deal: ["发牌", "Deal"],
  fillDeal: ["补 {count} 位电脑并发牌", "Deal with {count} new bots"],
  fillDeal_one: ["补 1 位电脑并发牌", "Deal with 1 new bot"],
  nextDeal: ["发下一局", "Next deal"],
  newMatch: ["再开一场", "New match"],
  hand: ["我的手牌", "My hand"],
  cardCount: ["{count} 张", "{count} cards"],
  cardCount_one: ["{count} 张", "{count} card"],
  suggest: ["选一组可出的牌", "Select a legal play"],
  autoplay: ["托管", "Auto-play"],
  cancelAutoplay: ["取消托管", "Stop auto-play"],
  autoplayOn: ["托管中", "Auto-play on"],
  autoplayPassing: ["托管中，电脑正在为你换牌。", "Auto-play is choosing cards to pass."],
  autoplayPlaying: ["托管中，电脑正在为你出牌。", "Auto-play is taking your turn."],
  play: ["出牌", "Play"],
  playCards: ["出牌 · {cards}", "Play · {cards}"],
  confirmPass: ["确认换牌 {count}/3", "Pass cards {count}/3"],
  close: ["关闭", "Close"],
  leave: ["退出房间", "Leave room"],
  smallJoker: ["小王（黑色）", "Black Joker"],
  bigJoker: ["大王（红色）", "Red Joker"],
  spades: ["黑桃", "Spades"],
  hearts: ["红心", "Hearts"],
  clubs: ["梅花", "Clubs"],
  diamonds: ["方片", "Diamonds"],
  namedCard: ["{suit} {rank}", "{rank} of {suit}"],
  acrossPass: ["与对家互换", "Pass across"],
  leftPass: ["左传 {count} 位", "Pass {count} seats left"],
  leftPass_one: ["左传 {count} 位", "Pass {count} seat left"],
  rightPass: ["右传 {count} 位", "Pass {count} seats right"],
  rightPass_one: ["右传 {count} 位", "Pass {count} seat right"],
  passDescription: ["{direction} · 每人 3 张", "{direction} · 3 cards each"],
  passPreview: ["第 {number} 局 · {description}", "Deal {number} · {description}"],
  passTo: ["选 3 张牌传给 {name}（{direction}）。", "Choose 3 cards for {name} ({direction})."],
  passedWaiting: ["已选好，等待其他玩家换牌。", "Cards selected. Waiting for the other players."],
  received: ["收到 {name} 的牌 · {cards}", "Received from {name} · {cards}"],
  emptySeat: ["空位", "Open seat"],
  you: ["你", "You"],
  host: ["房主", "Host"],
  passed: ["已选", "Ready"],
  passing: ["换牌中", "Passing"],
  thinking: ["思考中", "Thinking"],
  playing: ["出牌中", "Playing"],
  seated: ["已入座", "Seated"],
  playedBy: ["{name}打出的牌", "Cards played by {name}"],
  occupancy: ["{count} / {capacity} 人入座", "{count} / {capacity} seated"],
  openSeats: ["还有 {count} 个空位。", "{count} seats open."],
  openSeats_one: ["还有 {count} 个空位。", "{count} seat open."],
  waitForHost: ["等待房主发牌。", "Waiting for the host to deal."],
  passProgress: ["{ready} / {count} 位玩家已选好牌。", "{ready} / {count} ready to pass."],
  lost: ["负", "Lost"],
  matchEnd: ["整场结束", "Match over"],
  dealEnd: ["本局结束", "Deal over"],
  dealNumber: ["第 {number} 局", "Deal {number}"],
  trickNumber: ["第 {number} 墩", "Trick {number}"],
  heartsBroken: ["♥ 红心已破", "♥ Hearts broken"],
  heartsClosed: ["♥ 红心未破", "♥ Hearts unbroken"],
  trickWinner: ["{name} 赢墩 · +{points} 分", "{name} wins · +{points}"],
  earlyEndNote: ["52 分已全部出完，没分了，本局提前结束", "All 52 points are out — no points left, deal ended early"],
  shotMoon: ["{name} 全收，其他玩家各加 52 分", "{name} shoots the moon. Everyone else adds 52."],
  throwFailed: ["{name} 甩牌失败。{challenger} 展示 {shown}，首家改出 {forced}。", "{name}'s throw failed. {challenger} showed {shown}, so the lead is {forced}."],
  noHistory: ["还没有结束的墩。", "No completed tricks yet."],
  historyTrick: ["第 {deal} 局 · 第 {trick} 墩", "Deal {deal} · Trick {trick}"],
  historyLimit: ["最近 100 墩", "Last 100 tricks"],
  historyError: ["记录加载失败，请收起后重试。", "Could not load history. Close and reopen it to retry."],
  someoneTurn: ["轮到 {name}。", "{name}'s turn."],
  followTurn: ["轮到你 · 跟 {suit}，出 {cards}。", "Your turn · Follow {suit} with {cards}."],
  lockedFollowTurn: ["同花色牌已锁定，请再选 {cards} 垫牌。", "Cards in the led suit are locked in. Choose {cards} to discard."],
  discardTurn: ["请选 {cards} 垫牌。", "Choose {cards} to discard."],
  leadTurn: ["轮到你领牌。", "Your turn to lead."],
  rulesDealTitle: ["发牌与换牌", "Deal and pass"],
  rulesDeal: ["3–7 人使用两副牌，按人数平分手牌。每局每人传 3 张牌。第一局向左传一位，此后每局再多移一位，直到向右传一位，下一局再从左一位开始。开打时，系统自动替持有梅花 2 的玩家单出这张牌。", "Deal two decks evenly among 3–7 players. Each player passes 3 cards every deal. Start one seat to the left and move one seat farther each deal until you reach one seat to the right. The next deal starts again one seat to the left. The 2 of clubs is automatically played on behalf of its holder to open the first trick."],
  rulesFollowTitle: ["领牌与跟牌", "Lead and follow"],
  rulesFollow: ["同一墩每人出同样张数。优先跟首家的花色，花色不足时再垫牌。首家有拖拉机或对子时，跟家优先用同花色的拖拉机和对子跟打。拖拉机是两个或更多连续的对子。", "Play the same number of cards as the leader. Follow suit as far as you can, then discard from other suits. Match tractors and pairs in the led suit when possible. A tractor is two or more consecutive pairs."],
  rulesRanksTitle: ["比牌与红心破门", "Card ranks and breaking hearts"],
  rulesRanks: ["首家花色中，跟上首家拖拉机和对子越多的牌越小（拖拉机小于对子，对子小于单张；首家未出对子时，跟出对子按单张比）。跟牌结构相同时，取各自最大的成分按点数比较（有散牌大于无散牌，同类按最大点数比较），同点后出者大。红色 Joker 大于黑色 Joker，两张 Joker 都算最大的红心，垫出时也大于其他花色。红心出现在桌上前，手里还有其他花色就不能领红心。", "In the led suit, matching more of the lead's tractors and pairs makes a play weaker (tractors lose to pairs, and pairs lose to singles; if the lead has no pairs, paired follow cards count as singles). Between plays that match the same pattern, compare their largest component (singles beat pairs, pairs beat tractors, then by highest rank); the later play wins ties. The red joker beats the black joker. Both count as the highest hearts and can beat other suits when discarded. You cannot lead hearts until a heart has been played, unless hearts are all you have."],
  rulesThrowTitle: ["甩牌", "Throws"],
  rulesThrow: ["可以领出同花色的多个成分。若有人能展示一个同花色、同类同长度且更小的成分，甩牌失败，首家必须从所选牌里打出点数最大的一张。", "You may lead several parts in the same suit as a throw. If another player can show a weaker part of the same suit, type, and length, the throw fails and you play the highest-ranked card from it."],
  rulesScoreTitle: ["计分", "Scoring"],
  rulesScore: ["每张红心 1 分，黑桃 Q 13 分，两张 Joker 都是 0 分。赢墩者拿分并领下一墩。一局拿到 50 分或以上即为全收，本人加 0 分，其他玩家各加 52 分。任一玩家的总分达到结束分数时结束，达到该分数的玩家判负。", "Hearts score 1 point each, the queen of spades scores 13, and jokers score 0. The trick winner takes the points and leads next. Take at least 50 points in a deal to shoot the moon. You add 0 and everyone else adds 52. The match ends when anyone reaches the score limit. Everyone at or above it loses."],
  connectionLost: ["连接中断，请稍后重试。", "Connection lost. Try again shortly."],
  serviceUnavailable: ["服务器暂不可用，请稍后重试。", "Server unavailable. Try again shortly."],
  reconnectingRoom: ["无法连接牌桌，正在重试。", "Could not reach the table. Retrying."],
  badRoomCode: ["请输入 6 位有效房间码。", "Enter a valid 6-character room code."],
  seatExpired: ["当前座位会话已失效，请重新加入。", "Your seat session has expired. Join again."],
  hostSeats: ["只有房主可以调整座位。", "Only the host can change seats."],
  lobbySeats: ["请在发牌前调整座位。", "Change seats before the deal starts."],
  capacityTaken: ["已有 {people} 位真人入座，不能设为 {capacity} 人。", "{people} human players are already seated. The table cannot shrink to {capacity}."],
  noBots: ["房间里没有电脑玩家。", "There are no bots to remove."],
  roomFull: ["房间已满。", "The room is full."],
  hostDeal: ["只有房主可以发牌。", "Only the host can deal."],
  dealRunning: ["这一局正在进行。", "A deal is already in progress."],
  morePlayers: ["还差 {count} 位玩家。", "{count} more players needed."],
  morePlayers_one: ["还差 {count} 位玩家。", "{count} more player needed."],
  passUnavailable: ["当前不能提交换牌。", "You cannot pass cards right now."],
  invalidAutoplay: ["托管状态无效。", "Invalid auto-play setting."],
  autoplayActive: ["请先取消托管。", "Stop auto-play to take your turn."],
  pickThree: ["请选择 3 张手牌。", "Choose exactly 3 cards."],
  invalidSelection: ["请从自己的手牌中选择。", "Choose cards from your own hand."],
  staleTurn: ["牌桌已更新，请按当前回合出牌。", "The table has moved on. Play on your current turn."],
  invalidCapacity: ["请选择 3 到 7 人。", "Choose 3 to 7 players."],
  enterNickname: ["请输入昵称。", "Enter a nickname."],
  invalidNickname: ["昵称须为 1 到 16 个可见字符。", "Use 1 to 16 visible characters for your nickname."],
  invalidLimit: ["结束分数须为 1 到 9999 的整数。", "Enter a whole-number score limit from 1 to 9999."],
  roomMissing: ["找不到这个房间，可能已经关闭。", "That room may have closed. It could not be found."],
  roomsBusy: ["目前房间已满，请稍后再试。", "The server has reached its room limit. Try again shortly."],
  roomStarted: ["牌局已开始，无法加入新座位。", "The match has already started."],
  nameTaken: ["这个昵称已被使用。", "That nickname is already in use."],
  seatReserved: ["牌局进行期间会保留你的座位。", "Your seat stays reserved during the match."],
  jsonRequired: ["请求必须使用 JSON。", "This request must use JSON."],
  invalidLength: ["请求长度无效。", "Invalid request length."],
  bodyTooLarge: ["请求长度超出限制。", "The request is too large."],
  invalidRequest: ["请求格式无效。", "Invalid request format."],
  joinFirst: ["请先加入房间。", "Join a room first."],
  pageMissing: ["页面不存在。", "Page not found."],
  invalidAddress: ["请求地址无效。", "Invalid request address."],
  actionMissing: ["操作不存在。", "That action is unavailable."],
  invalidCards: ["牌的选择无效。", "Invalid card selection."],
  trickCount: ["这一墩需要出 {count} 张牌。", "Play {count} cards this trick."],
  trickCount_one: ["这一墩需要出 {count} 张牌。", "Play {count} card this trick."],
  followSuit: ["请优先跟出首家的花色。", "Follow the led suit as far as you can."],
  followPattern: ["请优先跟出同花色的拖拉机和对子。", "Match available tractors and pairs in the led suit."],
  openingClub: ["首墩须单出梅花 2。", "The first trick must open with the 2 of clubs alone."],
  mixedLead: ["领出多张牌时，必须使用同一花色。", "Lead multiple cards in the same suit."],
  unbrokenHearts: ["红心未破，手里还有其他花色时不能领出红心。", "Hearts are unbroken. Lead another suit if you have one."],
};

function preferredLocale() {
  let saved;
  try {
    saved = localStorage.getItem(languageKey);
  } catch {
    // Browser preferences still work when storage is unavailable.
  }
  if (supportedLocales.includes(saved)) return saved;
  const languages = navigator.languages?.length ? navigator.languages : [navigator.language || ""];
  for (const language of languages) {
    const base = language.toLowerCase().split("-")[0];
    if (supportedLocales.includes(base)) return base;
  }
  return "zh";
}

let locale = preferredLocale();

function saveLocale() {
  try {
    localStorage.setItem(languageKey, locale);
  } catch {
    // The selected locale stays active for this page.
  }
}

function t(key, values = {}, fallback = "") {
  const form = values.count === 1 ? messages[`${key}_one`] : undefined;
  const message = (form || messages[key])?.[supportedLocales.indexOf(locale)] || fallback;
  return message.replace(/\{(\w+)\}/g, (match, name) => values[name] ?? match);
}

function translateDocument() {
  document.documentElement.lang = locale === "zh" ? "zh-CN" : "en";
  document.title = t("title");
  document.querySelector('meta[name="description"]').content = t("description");
  for (const node of document.querySelectorAll("[data-i18n]")) node.textContent = t(node.dataset.i18n);
  for (const node of document.querySelectorAll("[data-i18n-placeholder]")) node.placeholder = t(node.dataset.i18nPlaceholder);
  for (const node of document.querySelectorAll("[data-i18n-label]")) node.setAttribute("aria-label", t(node.dataset.i18nLabel));
  document.getElementById("language").value = locale;
}
