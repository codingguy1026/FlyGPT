"use client";

import { useRef, useState } from "react";
import styles from "./page.module.css";

export default function FlyBrainViewer({ url }: { url: string }) {
  const [visible, setVisible] = useState(false);
  const revealRef = useRef<HTMLButtonElement>(null);
  const hideRef = useRef<HTMLButtonElement>(null);

  function toggle(next: boolean) {
    setVisible(next);
    requestAnimationFrame(() => {
      (next ? hideRef : revealRef).current?.focus();
    });
  }

  return (
    <>
      <div className={styles.viewerBar}>
        <span><i /> {visible ? "VIEWER CONFIGURED" : "VIEWER HIDDEN"}</span>
        {visible && (
          <>
            <button ref={hideRef} className={styles.secondaryButton} type="button" onClick={() => toggle(false)}>뇌 시각화 숨기기</button>
            <a href={url} target="_blank" rel="noopener noreferrer">독립 창에서 열기 ↗</a>
          </>
        )}
      </div>
      {visible ? (
        <>
          <iframe
            className={styles.frame}
            src={url}
            title="FlyBrain 독립 신경 발화 시뮬레이션"
            referrerPolicy="no-referrer"
            loading="lazy"
            sandbox="allow-scripts allow-same-origin"
            allow="fullscreen"
          />
          <p className={styles.help}>화면이 표시되지 않으면 독립 창에서 열고 시뮬레이션 서버가 실행 중인지 확인하세요. 위 상태는 URL 설정 여부만 표시합니다.</p>
        </>
      ) : (
        <div className={styles.warning} aria-labelledby="flybrain-warning-title">
          <span className={styles.warningLabel}>⚠ 시각적 콘텐츠 안내</span>
          <h2 id="flybrain-warning-title">초파리 뇌 시각화를 표시할까요?</h2>
          <p>이 화면에는 초파리 뇌의 신경 구조와 움직이거나 깜빡이는 뉴런 시각화가 나타날 수 있습니다. 이러한 이미지에 민감하다면 열지 않아도 됩니다.</p>
          <div className={styles.warningActions}>
            <a className={styles.secondaryButton} href="/">대화로 돌아가기</a>
            <button ref={revealRef} className={styles.primary} type="button" onClick={() => toggle(true)}>확인했어요 · 시각화 보기</button>
          </div>
          <p className={styles.help}>버튼을 누르기 전에는 시뮬레이션 화면을 불러오지 않습니다.</p>
        </div>
      )}
    </>
  );
}
