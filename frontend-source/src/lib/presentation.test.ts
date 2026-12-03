import assert from 'node:assert/strict';
import { test } from 'node:test';
import { padText, reasonText, statusText, stages } from './presentation.ts';

test('operator wording retains four backend outcomes and six stages', () => {
  assert.deepEqual(Object.keys(statusText).sort(), ['manual_review', 'not_evaluable', 'not_verified', 'verified']);
  assert.equal(statusText.not_evaluable, 'Проверка невозможна');
  assert.equal(stages.length, 6);
});

test('PAD and uncertainty are separate from matching', () => {
  assert.match(padText('possible_spoof'), /подмена/);
  assert.match(padText('uncalibrated'), /не откалиброван/);
  assert.match(reasonText.matching_uncalibrated, /не откалиброван/);
  assert.match(padText('ambiguous_faces'), /несколько лиц/);
  assert.match(reasonText.pad_multiple_faces, /несколько лиц/);
});
