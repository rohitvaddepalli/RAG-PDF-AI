import React from 'react';

const HEADING_RE = /^(#{1,4})\s+(.+)$/;
const BOLD_LINE_RE = /^\*\*[^*]+\*\*:?$/;
const BULLET_ITEM_RE = /^\s*([*\-•])\s+/;
const ORDERED_ITEM_RE = /^\s*\d+\.\s+/;
const INLINE_TOKEN_RE = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;

function normalizeLatexSymbols(text) {
  return text
    .replace(/\$\\rightarrow\$/g, '→')
    .replace(/\\rightarrow/g, '→')
    .replace(/\$\\leftarrow\$/g, '←')
    .replace(/\\leftarrow/g, '←')
    .replace(/\$\\leftrightarrow\$/g, '↔')
    .replace(/\\leftrightarrow/g, '↔');
}

function isBlockStarter(rawLine) {
  const trimmed = rawLine.trim();
  return (
    HEADING_RE.test(trimmed) ||
    BOLD_LINE_RE.test(trimmed) ||
    BULLET_ITEM_RE.test(rawLine) ||
    ORDERED_ITEM_RE.test(rawLine)
  );
}

function renderInline(text) {
  const cleaned = normalizeLatexSymbols(text);
  const tokens = [];
  INLINE_TOKEN_RE.lastIndex = 0;

  let lastIndex = 0;
  let match;
  let key = 0;

  while ((match = INLINE_TOKEN_RE.exec(cleaned)) !== null) {
    if (match.index > lastIndex) {
      tokens.push(cleaned.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      tokens.push(<strong key={key++}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith('`') && token.endsWith('`')) {
      tokens.push(<code key={key++} className="inline-code">{token.slice(1, -1)}</code>);
    } else if (token.startsWith('*') && token.endsWith('*')) {
      tokens.push(<em key={key++}>{token.slice(1, -1)}</em>);
    }
    lastIndex = INLINE_TOKEN_RE.lastIndex;
  }

  if (lastIndex < cleaned.length) {
    tokens.push(cleaned.slice(lastIndex));
  }
  return tokens;
}

export default function FormattedAnswer({ text }) {
  if (!text) return null;

  const lines = text.split(/\r?\n/);
  const blocks = [];
  let lineIndex = 0;

  while (lineIndex < lines.length) {
    const rawLine = lines[lineIndex];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      lineIndex++;
      continue;
    }

    const headingMatch = trimmed.match(HEADING_RE);
    if (headingMatch) {
      const HeadingTag = headingMatch[1].length <= 2 ? 'h4' : 'h5';
      blocks.push(
        <HeadingTag key={blocks.length} className="answer-heading">
          {renderInline(headingMatch[2])}
        </HeadingTag>,
      );
      lineIndex++;
      continue;
    }

    if (BOLD_LINE_RE.test(trimmed)) {
      blocks.push(
        <h4 key={blocks.length} className="answer-heading">
          {renderInline(trimmed)}
        </h4>,
      );
      lineIndex++;
      continue;
    }

    if (BULLET_ITEM_RE.test(rawLine)) {
      const items = [];
      while (lineIndex < lines.length && BULLET_ITEM_RE.test(lines[lineIndex])) {
        const line = lines[lineIndex];
        items.push({
          indent: line.search(/\S/),
          content: line.replace(BULLET_ITEM_RE, ''),
        });
        lineIndex++;
      }
      blocks.push(
        <ul key={blocks.length} className="answer-list">
          {items.map((item, idx) => (
            <li
              key={idx}
              className={item.indent >= 2 ? 'answer-subitem' : undefined}
            >
              {renderInline(item.content)}
            </li>
          ))}
        </ul>,
      );
      continue;
    }

    if (ORDERED_ITEM_RE.test(rawLine)) {
      const items = [];
      while (lineIndex < lines.length && ORDERED_ITEM_RE.test(lines[lineIndex])) {
        items.push(lines[lineIndex].replace(ORDERED_ITEM_RE, ''));
        lineIndex++;
      }
      blocks.push(
        <ol key={blocks.length} className="answer-list answer-olist">
          {items.map((content, idx) => (
            <li key={idx}>{renderInline(content)}</li>
          ))}
        </ol>,
      );
      continue;
    }

    const paragraphLines = [];
    while (lineIndex < lines.length && lines[lineIndex].trim() && !isBlockStarter(lines[lineIndex])) {
      paragraphLines.push(lines[lineIndex].trim());
      lineIndex++;
    }
    blocks.push(
      <p key={blocks.length} className="answer-paragraph">
        {renderInline(paragraphLines.join(' '))}
      </p>,
    );
  }

  return <div className="formatted-answer">{blocks}</div>;
}
