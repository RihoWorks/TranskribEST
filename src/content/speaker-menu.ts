import type { StoredVoiceSummary } from "../types/messages/speaker";

export type SpeakerMenuLine = {
  speakerId?: string;
  speakerLabel?: string;
};

export type SpeakerMenuSpeaker = {
  speakerId: string;
  label: string;
  color?: string;
  isNew?: boolean;
};

export type SpeakerMenuMergeTarget = SpeakerMenuSpeaker & {
  lineCount: number;
};

export type SpeakerMenuState = {
  line: SpeakerMenuLine;
  unknownSpeakerId: string;
  defaultLabel: string;
  knownVoices: StoredVoiceSummary[];
  speakers: SpeakerMenuSpeaker[];
  mergeTargets: SpeakerMenuMergeTarget[];
  sourceLineCount: number;
  // What "move" moves: the line, or - in the paragraph view, where one chip heads several
  // sentences - the whole paragraph the chip belongs to.
  moveScope: "rida" | "lõik";
  storedName?: string;
  offeredAvailable: boolean;
  suggestedName?: string;
  customLabel: boolean;
};

export type SpeakerMenuActions = {
  rename: (speakerId: string, name: string) => void;
  acceptOffered: (speakerId: string, name: string) => void;
  confirmSuggested: (speakerId: string, name: string) => void;
  dismissSuggested: (speakerId: string) => void;
  rejectStored: (speakerId: string, name: string) => void;
  assignLine: (speakerId: string) => void;
  mergeSpeakers: (intoId: string) => void;
  close: () => void;
};

export function createSpeakerMenu(
  container: HTMLElement,
  anchor: HTMLElement,
  state: SpeakerMenuState,
  actions: SpeakerMenuActions
): HTMLDivElement {
  const menu = document.createElement("div");
  menu.className = "et-menu";
  menu.append(menuHead(state, actions), menuList(state, actions));
  container.append(menu);
  positionMenu(menu, anchor);
  return menu;
}

function menuHead(state: SpeakerMenuState, actions: SpeakerMenuActions): HTMLDivElement {
  const head = document.createElement("div");
  head.className = "et-menu-head";
  const name = document.createElement("span");
  name.className = "et-menu-name";
  name.textContent = state.line.speakerLabel ?? state.defaultLabel;
  head.append(name);
  if (state.line.speakerId && state.line.speakerId !== state.unknownSpeakerId) {
    const edit = document.createElement("button");
    edit.type = "button";
    edit.className = "et-menu-edit";
    edit.textContent = "✎";
    edit.title = "Nimeta ümber";
    edit.addEventListener("click", () => startInlineRename(state, actions, head, name));
    head.append(edit);
  }
  return head;
}

function menuList(state: SpeakerMenuState, actions: SpeakerMenuActions): HTMLDivElement {
  const list = document.createElement("div");
  list.className = "et-menu-list";
  const speakerId = state.line.speakerId;
  if (!speakerId) {
    return list;
  }

  if (state.storedName && state.offeredAvailable) {
    const accept = menuItem(`Jäta see ka ${state.storedName} hääleks`, "et-menu-item et-menu-accept");
    accept.title = `See salvestus tundis ${state.storedName} ära, aga ei julgenud kuuldut ise juurde õppida. Lisa see tema häälte hulka, et ta järgmisel korral kindlamini ära tuntaks.`;
    accept.addEventListener("click", () => {
      actions.acceptOffered(speakerId, state.storedName!);
      actions.close();
    });
    list.append(accept);
  }

  if (state.suggestedName && !state.customLabel) {
    const confirm = menuItem(`See on ${state.suggestedName}`, "et-menu-item et-menu-accept");
    confirm.title = `See kõneleja sarnaneb salvestatud häälega ${state.suggestedName}, aga jäi nimetamise lävest allapoole. Kinnita, kui see on tema.`;
    confirm.addEventListener("click", () => {
      actions.confirmSuggested(speakerId, state.suggestedName!);
      actions.close();
    });
    list.append(confirm);

    const dismiss = menuItem(`Ei ole ${state.suggestedName}`);
    dismiss.title = "Võta küsimus maha. Midagi ei nimetata ega salvestata.";
    dismiss.addEventListener("click", () => {
      actions.dismissSuggested(speakerId);
      actions.close();
    });
    list.append(dismiss);
  }

  if (state.storedName && state.customLabel) {
    const reject = menuItem(`Ei ole ${state.storedName}`, "et-menu-item et-menu-reject");
    reject.title = `Võta nimi sellelt kõnelejalt ja unusta see, mida see salvestus ${state.storedName} kohta juurde õppis.`;
    reject.addEventListener("click", () => {
      actions.rejectStored(speakerId, state.storedName!);
      actions.close();
    });
    list.append(reject);
  }

  const moveHint = document.createElement("div");
  moveHint.className = "et-menu-section";
  moveHint.textContent = `Tõsta see ${state.moveScope}`;
  list.append(moveHint);
  for (const speaker of state.speakers) {
    const item = speakerItem(speaker, speaker.isNew ? "Uus kõneleja" : speaker.label);
    if (speaker.isNew) {
      item.title = `Tõsta see ${state.moveScope} eraldi uue kõneleja alla.`;
    }
    if (speaker.speakerId === speakerId) {
      item.classList.add("et-menu-active");
      item.disabled = true;
    } else {
      item.addEventListener("click", () => {
        actions.assignLine(speaker.speakerId);
        actions.close();
      });
    }
    list.append(item);
  }

  if (speakerId !== state.unknownSpeakerId && state.mergeTargets.length > 0) {
    const mergeHint = document.createElement("div");
    mergeHint.className = "et-menu-section";
    mergeHint.textContent = "Sama kõneleja mis";
    list.append(mergeHint);
    const sourceLabel = state.line.speakerLabel ?? state.defaultLabel;
    for (const speaker of state.mergeTargets) {
      const item = speakerItem(speaker, `${speaker.label} (${speaker.lineCount} rida)`);
      item.classList.add("et-menu-merge");
      item.title = `Kõnelejal ${speaker.label} on ${speaker.lineCount} rida, lisandub kõnelejalt ${sourceLabel} veel ${state.sourceLineCount} rida - kokku ${speaker.lineCount + state.sourceLineCount} rida.`;
      item.addEventListener("click", () => {
        actions.mergeSpeakers(speaker.speakerId);
        actions.close();
      });
      list.append(item);
    }
  }

  return list;
}

function menuItem(label: string, className = "et-menu-item"): HTMLButtonElement {
  const item = document.createElement("button");
  item.type = "button";
  item.className = className;
  const text = document.createElement("span");
  text.className = "et-menu-item-label";
  text.textContent = label;
  item.append(text);
  return item;
}

function speakerItem(speaker: SpeakerMenuSpeaker, label = speaker.label): HTMLButtonElement {
  const item = menuItem(label);
  const dot = document.createElement("span");
  dot.className = "et-menu-dot";
  if (speaker.color) {
    dot.style.background = speaker.color;
  }
  item.prepend(dot);
  return item;
}

function startInlineRename(
  state: SpeakerMenuState,
  actions: SpeakerMenuActions,
  head: HTMLElement,
  name: HTMLElement
): void {
  const speakerId = state.line.speakerId;
  if (!speakerId) {
    return;
  }
  const input = document.createElement("input");
  input.className = "et-menu-input";
  input.value = state.line.speakerLabel ?? state.defaultLabel;
  input.spellcheck = false;
  const nameList = knownNamesList(state.knownVoices);
  if (nameList) {
    input.setAttribute("list", nameList.id);
    head.append(nameList);
  }

  let committed = false;
  const commit = () => {
    if (committed) {
      return;
    }
    committed = true;
    nameList?.remove();
    const next = input.value.trim();
    if (next) {
      actions.rename(speakerId, next);
    }
    actions.close();
  };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      commit();
    } else if (event.key === "Escape") {
      event.preventDefault();
      committed = true;
      nameList?.remove();
      actions.close();
    }
  });
  input.addEventListener("blur", commit);

  head.replaceChild(input, name);
  input.focus();
  input.select();
}

function knownNamesList(voices: StoredVoiceSummary[]): HTMLDataListElement | undefined {
  if (voices.length === 0) {
    return undefined;
  }
  const list = document.createElement("datalist");
  list.id = "et-transcriber-known-names";
  for (const voice of voices) {
    const option = document.createElement("option");
    option.value = voice.name;
    option.label =
      voice.prints.length > 1
        ? `${voice.prints.length} salvestust · ${Math.round(voice.seconds)} s`
        : `${Math.round(voice.seconds)} s`;
    list.append(option);
  }
  return list;
}

function positionMenu(menu: HTMLElement, anchor: HTMLElement): void {
  const rect = anchor.getBoundingClientRect();
  menu.style.top = `${rect.bottom + 4}px`;
  menu.style.left = `${rect.left}px`;
  requestAnimationFrame(() => {
    const menuRect = menu.getBoundingClientRect();
    if (menuRect.right > window.innerWidth - 8) {
      menu.style.left = `${Math.max(8, window.innerWidth - 8 - menuRect.width)}px`;
    }
    if (menuRect.bottom > window.innerHeight - 8) {
      menu.style.top = `${Math.max(8, rect.top - 4 - menuRect.height)}px`;
    }
  });
}
