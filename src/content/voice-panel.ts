import { VOICE_STORE_WARN_ABOVE } from "../background/voice-limits";
import type { StoredVoiceSummary } from "../types/messages/speaker";

export type VoicePanelState = {
  rememberVoices: boolean;
  storedVoices: number;
  storedVoiceList: StoredVoiceSummary[];
  voiceListOpen: boolean;
  expandedVoice?: string;
  forgetArmed: boolean;
  stopPending: boolean;
};

export type VoicePanelActions = {
  toggleRemember: () => void;
  setExpandedVoice: (voiceId?: string) => void;
  forgetVoice: (profileIds: string[]) => void;
  forgetAll: () => void;
};

const WAIT_FOR_STOP_PASS =
  "Kustutamine ootab, kuni kõnelejate täpsustamine lõpeb - muidu jõuab pass anda nime häälele, mida enam pole.";

const peopleLabel = (count: number) => (count === 1 ? "1 inimene" : `${count} inimest`);
const printsLabel = (count: number) => (count === 1 ? "1 häälejälg" : `${count} häälejälge`);
const storedPrintCount = (voices: StoredVoiceSummary[]) =>
  voices.reduce((total, voice) => total + voice.prints.length, 0);

export function paintRememberVoices(button: HTMLButtonElement, state: VoicePanelState): void {
  button.classList.toggle("et-remember-on", state.rememberVoices);
  button.setAttribute("aria-expanded", state.voiceListOpen ? "true" : "false");
  button.replaceChildren(document.createTextNode(rememberVoiceLabel(state)));
  button.title = state.voiceListOpen
    ? "Peida salvestatud hääled."
    : state.rememberVoices
      ? "Vaata salvestatud hääli, kustuta neid ja lülita mäletamine välja."
      : "Vaata salvestatud hääli ja lülita mäletamine sisse.";
}

export function renderVoiceList(container: HTMLDivElement, state: VoicePanelState, actions: VoicePanelActions): void {
  container.hidden = !state.voiceListOpen;
  container.replaceChildren();
  if (!state.voiceListOpen) {
    return;
  }

  container.append(voiceMemorySwitch(state, actions));
  if (state.storedVoices === 0) {
    const empty = document.createElement("div");
    empty.className = "et-voice-row et-voice-empty";
    empty.textContent = state.rememberVoices
      ? "Ühtki häält pole veel salvestatud. Nime andmine ongi see tegu, mis hääle salvestab."
      : "Ühtki häält pole salvestatud.";
    container.append(empty);
    return;
  }

  container.append(voiceTally(state));
  for (const voice of state.storedVoiceList) {
    container.append(voiceRow(voice, state, actions));
    if (state.expandedVoice !== voice.id || voice.prints.length < 2) {
      continue;
    }
    for (const print of voice.prints) {
      container.append(voicePrintRow(voice, print, state, actions));
    }
  }
  container.append(forgetAllButton(state, actions));
}

function rememberVoiceLabel(state: VoicePanelState): string {
  if (state.rememberVoices) {
    return state.storedVoices > 0 ? `Mäletan ${state.storedVoices} inimese häält` : "Mäletan hääli";
  }
  return state.storedVoices > 0 ? `Ei mäleta (${state.storedVoices} salves)` : "Hääli ei mäleta";
}

function voiceMemorySwitch(state: VoicePanelState, actions: VoicePanelActions): HTMLDivElement {
  const row = document.createElement("div");
  row.className = "et-voice-row et-voice-switch";
  const text = document.createElement("span");
  text.className = "et-voice-switch-text";
  text.textContent = state.rememberVoices
    ? "Hääli mäletatakse salvestuste vahel."
    : "Iga salvestus algab nullist. Sisselülitamisel jäetakse nimetatud kõnelejate hääled siia arvutisse meelde.";
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "et-voice-switch-button";
  toggle.textContent = state.rememberVoices ? "Lülita välja" : "Lülita sisse";
  toggle.title = state.rememberVoices
    ? "Lõpeta häälte kasutamine ja salvestamine. Juba salvestatu jääb alles."
    : "Sarnaste häälte või suure salve puhul võib üks inimene saada teise nime. Kontrolli nimesid.";
  toggle.addEventListener("click", () => actions.toggleRemember());
  row.append(text, toggle);
  return row;
}

function voiceTally(state: VoicePanelState): HTMLDivElement {
  const over = state.storedVoices > VOICE_STORE_WARN_ABOVE;
  const tally = document.createElement("div");
  tally.className = over ? "et-voice-row et-voice-tally et-voice-over-cap" : "et-voice-row et-voice-tally";
  tally.textContent = state.stopPending
    ? `${peopleLabel(state.storedVoices)} · ${printsLabel(storedPrintCount(state.storedVoiceList))} · kustutamine ootab`
    : `${peopleLabel(state.storedVoices)} · ${printsLabel(storedPrintCount(state.storedVoiceList))}`;
  tally.title = state.stopPending
    ? WAIT_FOR_STOP_PASS
    : over
      ? "Midagi ei kustutata sinu eest. Aga mida rohkem hääli salvestatud, seda tõenäolisem on, et keegi saab vale nime - kustuta neid, keda sa enam ära tunda ei taha."
      : "Midagi ei kustutata automaatselt - iga hääl jääb, kuni sa ta ise kustutad.";
  return tally;
}

function voiceRow(voice: StoredVoiceSummary, state: VoicePanelState, actions: VoicePanelActions): HTMLDivElement {
  const row = document.createElement("div");
  row.className = "et-voice-row";
  const label = document.createElement("span");
  label.className = "et-voice-name";
  label.textContent = voice.name;
  const count = voice.prints.length;
  const size = document.createElement("button");
  size.type = "button";
  size.className = "et-voice-seconds";
  size.textContent = `${printsLabel(count)} · ${Math.round(voice.seconds)} s`;
  size.title =
    count > 1
      ? `${count} häälejälge ${Math.round(voice.seconds)} sekundi kõnest. Klõps: näita neid ükshaaval.`
      : `Üks häälejälg, ${Math.round(voice.seconds)} sekundit kõnet. Mitu häälejälge eri salvestustest teevad äratundmise kindlamaks.`;
  size.disabled = count < 2;
  size.addEventListener("click", () => actions.setExpandedVoice(state.expandedVoice === voice.id ? undefined : voice.id));

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "et-voice-remove";
  remove.textContent = "×";
  remove.disabled = state.stopPending;
  remove.title = state.stopPending
    ? WAIT_FOR_STOP_PASS
    : `Kustuta see hääl${voice.name ? ` (${voice.name})` : ""}. Ülejäänud jäävad alles.`;
  remove.addEventListener("click", () => actions.forgetVoice(voice.prints.map((print) => print.id)));
  row.append(label, size, remove);
  return row;
}

function voicePrintRow(
  voice: StoredVoiceSummary,
  print: StoredVoiceSummary["prints"][number],
  state: VoicePanelState,
  actions: VoicePanelActions
): HTMLDivElement {
  const row = document.createElement("div");
  row.className = "et-voice-row et-voice-print";
  const when = document.createElement("span");
  when.className = "et-voice-name";
  when.textContent = new Date(print.lastHeardAt).toLocaleDateString("et-EE", { day: "numeric", month: "short" });
  const printSize = document.createElement("span");
  printSize.className = "et-voice-seconds";
  printSize.textContent = `${Math.round(print.seconds)} s`;
  const agreement = document.createElement("span");
  agreement.className = print.duplicate ? "et-voice-agreement et-voice-duplicate" : "et-voice-agreement";
  agreement.textContent = print.agreement === undefined ? "" : print.agreement.toFixed(2);
  agreement.title =
    print.agreement === undefined
      ? ""
      : print.duplicate
        ? `Üks teine ${voice.name} häälejälg on sellele ${print.agreement.toFixed(2)} lähedal - see siin ei kata midagi, mida too juba ei kata. Võib kustutada.`
        : `Lähim teine ${voice.name} häälejälg on ${print.agreement.toFixed(2)} kaugusel. Madal number tähendab, et see häälejälg katab midagi muud - see ei ole viga.`;
  const dropPrint = document.createElement("button");
  dropPrint.type = "button";
  dropPrint.className = "et-voice-remove";
  dropPrint.textContent = "×";
  dropPrint.disabled = state.stopPending;
  dropPrint.title = state.stopPending ? WAIT_FOR_STOP_PASS : `Kustuta see üks häälejälg. ${voice.name} ise jääb alles.`;
  dropPrint.addEventListener("click", () => actions.forgetVoice([print.id]));
  row.append(when, printSize, agreement, dropPrint);
  return row;
}

function forgetAllButton(state: VoicePanelState, actions: VoicePanelActions): HTMLButtonElement {
  const all = document.createElement("button");
  all.type = "button";
  all.className = "et-voice-forget-all";
  all.textContent = state.forgetArmed ? "Kindel? Kustuta kõik" : `Kustuta kõik ${peopleLabel(state.storedVoices)}`;
  all.disabled = state.stopPending;
  if (state.stopPending) {
    all.title = WAIT_FOR_STOP_PASS;
  }
  all.classList.toggle("et-forget-armed", state.forgetArmed);
  all.addEventListener("click", () => actions.forgetAll());
  return all;
}
