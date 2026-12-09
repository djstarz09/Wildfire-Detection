import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { ArrowRight, BrainCircuit, Flame, ShieldCheck } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export default function Auth({ mode }) {
  const { signIn, signUp, configured } = useAuth();
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [message, setMessage] = useState('');
  const [busy, setBusy] = useState(false);
  const navigate = useNavigate();
  const isSignup = mode === 'signup';

  async function submit(event) {
    event.preventDefault();
    setBusy(true);
    setMessage('');

    try {
      const { error, data } = isSignup
        ? await signUp(email, password)
        : await signIn(email, password);

      if (error) throw error;

      if (isSignup && !data.session) {
        setMessage('Account created. Check your email to confirm, then sign in.');
      } else {
        navigate('/');
      }
    } catch (error) {
      setMessage(error.message || 'Authentication failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="authscreen">
      <section className="authstory" aria-label="About WildfireAI">
        <Link className="brand authbrand" to="/login" aria-label="WildfireAI home">
          <span className="brandmark"><Flame aria-hidden="true" /></span>
          <span>Wildfire<span className="brandaccent">AI</span></span>
        </Link>

        <div className="storycontent">
          <p className="storyeyebrow">AI-assisted wildfire screening</p>
          <h1>A clearer view.<br /><span>A safer response.</span></h1>
          <p className="storycopy">
            A private workspace for screening landscape images, reviewing model results, and keeping your assessment history in one place.
          </p>

          <div className="storypoints">
            <div className="storypoint">
              <ShieldCheck aria-hidden="true" />
              <div><strong>Your own records</strong><span>Assessments stay with your account.</span></div>
            </div>
            <div className="storypoint">
              <BrainCircuit aria-hidden="true" />
              <div><strong>Model-assisted review</strong><span>Upload an image and inspect its screening result.</span></div>
            </div>
          </div>
        </div>

        <p className="storyfooter">WILDFIREAI · EXPERIMENTAL PROJECT</p>
      </section>

      <section className="authformside">
        <div className="authformwrap">
          <div className="authformmark"><Flame aria-hidden="true" /></div>
          <p className="formeyebrow">Welcome to WildfireAI</p>
          <h2>{isSignup ? 'Create your workspace' : 'Sign in to your workspace'}</h2>
          <p className="formintro">{isSignup ? 'Create an account to save and review your assessments.' : 'Enter your details to access your saved assessments.'}</p>

          {!configured && <p className="notice">Configure Supabase environment variables before using authentication.</p>}

          <form className="authform" onSubmit={submit}>
            <label htmlFor="auth-email">Email address</label>
            <input id="auth-email" type="email" autoComplete="email" placeholder="you@example.com" required value={email} onChange={event => setEmail(event.target.value)} />

            <label htmlFor="auth-password">Password</label>
            <input id="auth-password" type="password" autoComplete={isSignup ? 'new-password' : 'current-password'} placeholder="At least 6 characters" minLength="6" required value={password} onChange={event => setPassword(event.target.value)} />

            <button className="primary authsubmit" disabled={busy || !configured}>
              {busy ? 'Please wait…' : isSignup ? 'Create account' : 'Sign in'}
              {!busy && <ArrowRight aria-hidden="true" />}
            </button>
          </form>

          {message && <p className="notice" role="status">{message}</p>}

          <p className="authswitch">
            {isSignup ? 'Already have an account?' : "Don't have an account?"}{' '}
            <Link to={isSignup ? '/login' : '/signup'}>{isSignup ? 'Sign in' : 'Create account'}</Link>
          </p>

          <div className="authdisclaimer"><ShieldCheck aria-hidden="true" /><span>Experimental screening support only · Not an emergency service</span></div>
        </div>
      </section>
    </main>
  );
}
