import {
  providerAudioOmissions,
  type AudioContent,
  type ProviderContext,
  type ProviderMessage,
} from "@openclaw/ai/provider-types";
import type { TextContent } from "@openclaw/llm-core";
import { MAX_AUDIO_BYTES } from "@openclaw/media-core/constants";
import { applyPluginTextReplacements } from "./plugin-text-transforms.js";
import type { ReadToolOptions } from "./sessions/tools/read.js";

type Clip = Parameters<NonNullable<ReadToolOptions["onReadAudio"]>>[0];
type StoredClip = Omit<Clip, "data"> & { data: Buffer | string };
type Marker = {
  text: string;
  projected?: boolean;
  reservation: { remaining: number };
  bytes: number;
};
const attempts = new WeakMap<
  AbortSignal,
  {
    clips: WeakMap<Marker, StoredClip | null>;
    reservation: { remaining: number };
    spent: number;
    active: boolean;
  }
>();
const markers = new WeakMap<TextContent, Marker>();

export function isReadAudioBlock(block: TextContent) {
  return markers.get(block)?.text === block.text;
}

export function settleReadAudioMarker(source: TextContent, target?: TextContent) {
  const marker = markers.get(source);
  if (!marker || marker.projected) {
    return;
  }
  markers.delete(source);
  if (source.text === marker.text && target?.text === marker.text) {
    markers.set(target, marker);
  } else {
    marker.reservation.remaining += marker.bytes;
  }
}

export function createReadAudioReceiver(
  owner: AbortSignal,
  enabled: boolean | undefined,
  supportsAudio: boolean | "pending" | undefined,
): ReadToolOptions["onReadAudio"] {
  if (!enabled || !supportsAudio) {
    return undefined;
  }
  const attempt = attempts.get(owner) ?? {
    clips: new WeakMap<Marker, StoredClip | null>(),
    reservation: { remaining: MAX_AUDIO_BYTES },
    spent: 0,
    active: supportsAudio === true,
  };
  attempts.set(owner, attempt);
  const capture = (clip: Clip): TextContent => {
    owner.throwIfAborted();
    if (clip.data.length > attempt.reservation.remaining) {
      return {
        type: "text",
        text: "Audio omitted: recording limit reached. Read a shorter clip in a new turn.",
      };
    }
    attempt.reservation.remaining -= clip.data.length;
    const block: TextContent = {
      type: "text",
      text: `Read ${clip.mimeType} recording. Sound is available only in this turn.`,
    };
    const marker = { text: block.text, reservation: attempt.reservation, bytes: clip.data.length };
    markers.set(block, marker);
    attempt.clips.set(marker, { ...clip });
    return block;
  };
  return Object.assign(capture, {
    available: () => attempt.active,
    remainingBytes: () => attempt.reservation.remaining,
  });
}

export function projectReadAudio(
  context: ProviderContext,
  owner: AbortSignal,
  budget: { remaining: number },
  inputTransforms?: Parameters<typeof applyPluginTextReplacements>[1],
) {
  const attempt = attempts.get(owner);
  if (!attempt || owner.aborted) {
    return undefined;
  }
  attempt.active = true;
  const readAllowance = budget.remaining;
  let insertions: Map<number, ProviderMessage> | undefined;
  let content: (TextContent | AudioContent)[] = [];
  for (const [index, message] of context.messages.entries()) {
    if (message.role !== "toolResult") {
      continue;
    }
    if (!message.isError && Array.isArray(message.content)) {
      for (const block of message.content) {
        if (block?.type !== "text") {
          continue;
        }
        const marker = markers.get(block);
        if (!marker || marker.text !== block.text) {
          continue;
        }
        const clip = attempt.clips.get(marker);
        if (clip === undefined) {
          continue;
        }
        owner.throwIfAborted();
        if (!clip || marker.bytes > budget.remaining) {
          attempt.clips.set(marker, null);
          content.push({
            type: "text",
            text: "Audio omitted: recording history limit reached. Read a shorter clip.",
          });
          continue;
        }
        const bytes = marker.bytes;
        budget.remaining -= bytes;
        const first = !marker.projected;
        if (first) {
          marker.projected = true;
          attempt.spent += bytes;
        }
        if (typeof clip.data !== "string") {
          clip.data = clip.data.toString("base64");
        }
        const audio: AudioContent = {
          type: "audio",
          mimeType: clip.mimeType,
          data: clip.data,
        };
        providerAudioOmissions.set(audio, () => {
          if (attempt.clips.get(marker)) {
            attempt.clips.set(marker, null);
            if (first) {
              attempt.spent -= bytes;
              attempt.reservation.remaining += bytes;
            }
          }
        });
        content.push(
          {
            type: "text",
            text: `Recording from tool result ${message.toolCallId}${clip.path ? ` (${JSON.stringify(applyPluginTextReplacements(clip.path, inputTransforms))})` : ""}:`,
          },
          audio,
        );
      }
    }
    if (content.length && context.messages[index + 1]?.role !== "toolResult") {
      insertions ??= new Map();
      insertions.set(index, {
        role: "user",
        synthetic: true,
        readAudio: true,
        content,
        timestamp: message.timestamp,
      });
      content = [];
    }
  }
  attempt.reservation.remaining = Math.max(0, readAllowance - attempt.spent);
  return insertions;
}
