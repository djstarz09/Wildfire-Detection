import{createContext,useContext,useEffect,useState}from'react';import{supabase}from'../services/supabase';
const C=createContext(null);export function AuthProvider({children}){const[user,setUser]=useState(null),[loading,setLoading]=useState(true);
useEffect(()=>{if(!supabase){setLoading(false);return;}supabase.auth.getSession().then(({data})=>{setUser(data.session?.user??null);setLoading(false);});const{data:{subscription}}=supabase.auth.onAuthStateChange((_e,s)=>setUser(s?.user??null));return()=>subscription.unsubscribe();},[]);
return <C.Provider value={{user,loading,configured:!!supabase,signIn:(email,password)=>supabase.auth.signInWithPassword({email,password}),signUp:(email,password)=>supabase.auth.signUp({email,password}),signOut:()=>supabase.auth.signOut()}}>{children}</C.Provider>}
export const useAuth=()=>useContext(C);
