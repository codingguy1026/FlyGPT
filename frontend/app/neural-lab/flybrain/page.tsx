import type { Metadata } from "next";
import styles from "./page.module.css";

export const metadata: Metadata = {
  title: "FlyBrain | 파피티 Neural Lab",
  description: "MaleCNS 기반 독립 신경 발화 시뮬레이션",
};
export const dynamic = "force-dynamic";

function viewerUrl(): string | null {
  const raw = process.env.FLYBRAIN_VIEWER_URL?.trim();
  if (!raw) return null;
  try {
    const url = new URL(raw);
    const local = ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname);
    if (url.username || url.password || url.search || url.hash) return null;
    if (url.protocol !== "https:" && !(local && url.protocol === "http:")) return null;
    return url.href;
  } catch {
    return null;
  }
}

export default function FlyBrainLab() {
  const url = viewerUrl();

  return (
    <main className={styles.lab}>
      <header className={styles.header}>
        <a className={styles.brand} href="/">
          <img src="/papiti-mark.svg" width={32} height={32} alt="" />
          <span>papiti. <small>NEURAL LAB</small></span>
        </a>
        <a className={styles.back} href="/">대화로 돌아가기</a>
      </header>
      <section className={styles.intro}>
        <p className={styles.kicker}>01 / CONNECTOME SIMULATION</p>
        <h1>FlyBrain</h1>
        <p>MaleCNS v1.0 연결망에 기반한 가상 초파리의 신경 발화를 관찰하세요.</p>
        <p className={styles.note}>이 시뮬레이션의 발화는 파피티 채팅 라우터의 활성값과 별개입니다. 실제 생물의 실시간 측정값도 아닙니다.</p>
      </section>
      <section className={styles.viewer} aria-label="FlyBrain 시뮬레이션">
        <div className={styles.viewerBar}>
          <span><i /> {url ? "VIEWER CONFIGURED" : "VIEWER NOT CONFIGURED"}</span>
          {url && <a href={url} target="_blank" rel="noopener noreferrer">독립 창에서 열기 ↗</a>}
        </div>
        {url ? (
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
          <div className={styles.empty}>
            <h2>시뮬레이션 서버 연결 필요</h2>
            <p>FlyBrain을 별도로 설치하고 실행한 뒤 프런트엔드의 FLYBRAIN_VIEWER_URL 환경 변수를 설정하세요.</p>
            <a className={styles.primary} href="https://github.com/HEREISCB/flybrain" target="_blank" rel="noopener noreferrer">FlyBrain 설치 안내 ↗</a>
          </div>
        )}
      </section>
      <footer className={styles.footer}>
        <span>Simulation: <a href="https://github.com/HEREISCB/flybrain" target="_blank" rel="noopener noreferrer">FlyBrain · Chaitanya Benade</a> (MIT)</span>
        <span>Connectome: <a href="https://male-cns.janelia.org/" target="_blank" rel="noopener noreferrer">MaleCNS v1.0</a> (CC BY 4.0)</span>
      </footer>
    </main>
  );
}
